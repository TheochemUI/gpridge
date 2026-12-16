// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <exception>
#include <memory>
#include <vector>

#include "../../backend/Macros.h"
#include "KokkosBackend.h"

namespace gpr {
struct AtomsConfiguration;
}
namespace gpr::linalg {

struct KokkosMolecularStats {
    std::size_t input_bytes = 0, output_bytes = 0, descriptor_builds = 0,
                factorizations = 0, descriptor_entries = 0, appends = 0,
                reuses = 0;
};

/// True for a failed allocation in a Kokkos memory space.
bool isDeviceAllocationFailure(const std::exception& error) noexcept;

/// Device-owned inverse-distance GP. Coordinates, targets and noise enter
/// through host input boundaries; predictions and scalar fit derivatives
/// leave through output boundaries. Descriptors, joint covariances, factors,
/// coefficients and objective weights stay in the execution memory space.
class KokkosMolecularPosterior {
public:
    KokkosMolecularPosterior(const AtomsConfiguration& configuration,
                             double far_radius = 0.0);
    ~KokkosMolecularPosterior();
    KokkosMolecularPosterior(const KokkosMolecularPosterior&) = delete;
    KokkosMolecularPosterior& operator=(const KokkosMolecularPosterior&) =
        delete;

    bool matchesConfiguration(const AtomsConfiguration& configuration,
                              double far_radius) const;
    double condition(const EigenMatrix& rows, const Eigen::VectorXd& channels,
                     const Eigen::VectorXd& targets,
                     const Eigen::VectorXd& noise,
                     const Eigen::VectorXd& lengths, double magnitude,
                     double constant, double relative_nugget, double jitter,
                     bool append_only = false);
    /// log magnitude, then log length of each pair type; optional log noise.
    /// Appending keeps the relative nugget of the factor on the new rows, so
    /// the nugget must equal the one the factor was conditioned with.
    bool canAppend(Eigen::Index geometries, const Eigen::VectorXd& noise,
                   const Eigen::VectorXd& lengths, double magnitude,
                   double constant, double relative_nugget,
                   double jitter) const;
    std::array<double, 2> objectiveParts();
    Eigen::VectorXd downloadInverseDiagonal();
    Eigen::VectorXd gradient(double differentiable_noise = 0.0,
                             double data_term_scale = 1.0);
    /// The same gradient with the pair types of one length scale contracted
    /// together. `type_group[t]` is the group of pair type t, groups
    /// numbered from zero; the caller holds the lengths of a group equal.
    /// `group_slot[g]` is the pair type whose entry receives the derivative
    /// of group g, or -1 to drop it; every other length entry is zero.
    Eigen::VectorXd gradient(double differentiable_noise,
                             const std::vector<int>& type_group,
                             const std::vector<int>& group_slot,
                             double data_term_scale = 1.0);
    void predict(const EigenMatrix& rows, const Eigen::VectorXd& channels,
                 Eigen::VectorXd* mean, Eigen::VectorXd* variance,
                 bool stable_variance = false);
    void setTargets(const Eigen::VectorXd& targets);
    bool valid() const noexcept;
    /// The relative nugget the factor was conditioned with.
    double relativeNugget() const noexcept;
    Eigen::Index order() const noexcept;
    std::shared_ptr<const KokkosFactor> factorHandle() const;
    EigenMatrix downloadFactor() const;
    Eigen::VectorXd downloadAlpha() const;
    Eigen::VectorXd downloadFactorDiagonal() const;
    const EigenMatrix& trainingRows() const;
    /// True when conditioning on exactly these inputs would reuse the
    /// resident factor unchanged.
    bool matchesTraining(const EigenMatrix& rows,
                         const Eigen::VectorXd& channels,
                         const Eigen::VectorXd& noise,
                         const Eigen::VectorXd& lengths, double magnitude,
                         double constant, double nugget, double jitter) const;
    KokkosMolecularStats stats() const;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};
}  // namespace gpr::linalg
