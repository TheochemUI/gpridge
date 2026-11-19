// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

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
    /// `observation_rows` is the enlarged training-row count.
    bool canAppend(Eigen::Index observation_rows, const Eigen::VectorXd& noise,
                   const Eigen::VectorXd& lengths, double magnitude,
                   double constant, double jitter) const;
    std::array<double, 2> objectiveParts();
    Eigen::VectorXd downloadInverseDiagonal();
    Eigen::VectorXd gradient(double differentiable_noise = 0.0);
    void predict(const EigenMatrix& rows, const Eigen::VectorXd& channels,
                 Eigen::VectorXd* mean, Eigen::VectorXd* variance);
    void setTargets(const Eigen::VectorXd& targets);
    /// LOO scale from the last conditioning download. No copy.
    double cachedCalibration() const;
    /// Recompute the scale from the resident factor. Diagonal and precision
    /// bounds certify 1 without the inverse; otherwise the median scale is
    /// downloaded. One scalar crosses back.
    double refreshCalibration();
    /// Negative log marginal likelihood from the last conditioning download.
    double cachedObjective() const;
    struct LeaveOneOutReport {
        std::uint64_t components = 0;
        double nominal_probability = 0;
        double empirical_coverage = 0;
        double calibrated_coverage = 0;
        double calibration_scale = 0;
        double mean_standardized_residual = 0;
        double rms_standardized_residual = 0;
        double mean_log_predictive_density = 0;
    };
    /// Reductions of the resident coefficients. One download of the report.
    LeaveOneOutReport leaveOneOut(double nominal_probability,
                                  double variance_scale) const;
    /// Hyperparameter directional curvature of the resident NLML, without
    /// the host prior. One direction upload and one scalar download.
    double directionalCurvature(const Eigen::VectorXd& direction);
    /// Mean Hessian action at one geometry. One pack of the position, the
    /// direction and the output scale; one download of the action.
    bool meanHessianAction(const Eigen::VectorXd& position,
                           const Eigen::VectorXd& direction,
                           double output_scale, Eigen::VectorXd& action);
    bool valid() const noexcept;
    Eigen::Index order() const noexcept;
    std::shared_ptr<const KokkosFactor> factorHandle() const;
    EigenMatrix downloadFactor() const;
    Eigen::VectorXd downloadAlpha() const;
    Eigen::VectorXd downloadWhitenedTargets() const;
    Eigen::VectorXd downloadFactorDiagonal() const;
    const EigenMatrix& trainingRows() const;
    const Eigen::VectorXd& trainingChannels() const;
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
