// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_BO_CONSERVATIVE_FREE_ENERGY_GP_H_
#define GPR_BO_CONSERVATIVE_FREE_ENERGY_GP_H_

#include <Eigen/Dense>
#include <vector>

#include "gpr/bo/DerivativeGP.h"
#include "gpr/bo/KernelEmbedding.h"

namespace gpr::bo {

/// A mean force measured at a point of the collective-variable (or path)
/// space. The observed free-energy slope along `tangent` is
///   tangent . grad A(position) = force_sign * mean_force.
/// A thermodynamic-integration or PAFI worker reports the mean force as the
/// negative gradient of the free energy, which is force_sign = -1.
struct MeanForceObservation {
    Eigen::VectorXd position;
    /// Direction of the measured component. Not required to be a unit vector;
    /// the slope is tangent . grad A. Empty means the full force vector is
    /// given in `force`.
    Eigen::VectorXd tangent;
    double mean_force = 0.0;
    /// Standard error of the mean force. Zero is a noise-free datum.
    double standard_error = 0.0;
    /// Full force vector (used when tangent is empty).
    Eigen::VectorXd force;
};

struct FreeEnergyDifference {
    /// A(b) - A(a), in the units of the mean force times the distance.
    double mean = 0.0;
    double variance = 0.0;
    double standard_deviation = 0.0;
    /// Weights on the observed slopes, in the order the slopes were added.
    Eigen::VectorXd weights;
};

struct FreeEnergyProfile {
    /// A(path_k) - A(path_0).
    Eigen::VectorXd mean;
    /// Joint posterior covariance of the profile.
    Eigen::MatrixXd covariance;
};

struct FreeEnergyGradient {
    Eigen::VectorXd mean;
    Eigen::MatrixXd covariance;
};

/// Gaussian process prior on the free energy A itself, observed only through
/// its gradient. Because the model is a gradient field, the line integral of
/// the posterior mean slope between two points does not depend on the path,
/// and A(b) - A(a) has an analytic Gaussian posterior: an independent GP on
/// each force component does not have this property (its curl is not zero, so
/// line integrals depend on the path and have no analytic variance).
///
/// The constant in A is never identified, so the model has no constant basis
/// and free-energy differences are the only observable.
class ConservativeFreeEnergyGP {
public:
    /// force_sign is -1 when the supplied mean force is -grad A, +1 when it
    /// is +grad A. kT converts a difference to units of kT (zero disables).
    ConservativeFreeEnergyGP(KernelEmbedding embedding,
                             double force_sign = -1.0, double kT = 0.0,
                             DerivativeGPConfig config = {});

    /// Adds mean-force data; a datum with an empty tangent adds one slope per
    /// axis. Reconditions the model.
    void setObservations(const std::vector<MeanForceObservation>& data);
    [[nodiscard]] const DerivativeGP& process() const noexcept
    {
        return process_;
    }
    [[nodiscard]] double forceSign() const noexcept
    {
        return force_sign_;
    }
    [[nodiscard]] double kT() const noexcept
    {
        return kT_;
    }

    [[nodiscard]] FreeEnergyDifference deltaF(
        const Eigen::Ref<const Eigen::VectorXd>& a,
        const Eigen::Ref<const Eigen::VectorXd>& b) const;
    /// Free energy along a path (rows are points), relative to the first row.
    [[nodiscard]] FreeEnergyProfile profile(const Eigen::MatrixXd& path) const;
    /// Posterior of grad A at a point.
    [[nodiscard]] FreeEnergyGradient gradient(
        const Eigen::Ref<const Eigen::VectorXd>& x) const;
    /// Posterior mean force, force_sign * grad A.
    [[nodiscard]] Eigen::VectorXd force(
        const Eigen::Ref<const Eigen::VectorXd>& x) const;

    /// Line integral of the posterior mean slope along a polyline by
    /// Gauss-Legendre quadrature of the given order on each segment. It
    /// equals deltaF(first, last).mean up to quadrature error; the
    /// independent-component model cannot offer this.
    [[nodiscard]] double lineIntegral(const Eigen::MatrixXd& path,
                                      int order) const;

    /// Variance reduction of A(b) - A(a) from one more slope datum.
    [[nodiscard]] double varianceReduction(
        const Eigen::Ref<const Eigen::VectorXd>& a,
        const Eigen::Ref<const Eigen::VectorXd>& b,
        const Eigen::Ref<const Eigen::VectorXd>& position,
        const Eigen::Ref<const Eigen::VectorXd>& tangent,
        double standard_error) const;

    /// Unit tangents of a polyline by chord differences, second-order
    /// accurate at interior points of a nonuniform path.
    [[nodiscard]] static Eigen::MatrixXd pathTangents(
        const Eigen::MatrixXd& path);

private:
    [[nodiscard]] LinearFunctional differenceFunctional(
        const Eigen::Ref<const Eigen::VectorXd>& a,
        const Eigen::Ref<const Eigen::VectorXd>& b) const;

    DerivativeGP process_;
    double force_sign_;
    double kT_;
};

}  // namespace gpr::bo

#endif  // GPR_BO_CONSERVATIVE_FREE_ENERGY_GP_H_
