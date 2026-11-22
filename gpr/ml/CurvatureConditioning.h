// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_ML_CURVATURECONDITIONING_H_
#define GPR_ML_CURVATURECONDITIONING_H_

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <cstdint>
#include <vector>

#include "../../data_types/Coord.h"
#include "../covariance_functions/SexpatCF.h"

namespace gpr {

/// Linear second-order differential observation kind on the latent PES f(x).
enum class CurvatureObservationKind {
    /// Scalar directional curvature: v^T H(x) v (1 row).
    ScalarCurvature,
    /// Full directional Hessian-vector product: H(x) v (D rows).
    HvpVector,
};

/// Directional curvature or HVP observation in physical units.
struct CurvatureObservation {
    Coord R;
    Eigen::VectorXd direction;
    CurvatureObservationKind kind = CurvatureObservationKind::HvpVector;
    Eigen::VectorXd value;
    double noise_variance = 1.0e-6;

    [[nodiscard]] Eigen::Index channelCount() const noexcept
    {
        return kind == CurvatureObservationKind::ScalarCurvature
                   ? Eigen::Index{1}
                   : direction.size();
    }

    /// Construct a vector HVP observation H(R0) * direction = hvp.
    [[nodiscard]] static CurvatureObservation fromHvp(
        const Coord& R0, const Eigen::VectorXd& direction,
        const Eigen::VectorXd& hvp, double noise_variance = 1.0e-6);

    /// Construct an HVP observation from a dimer rotation pair (R0, R0 + sep*n)
    /// with measured gradients g0 = g(R0) and g1 = g(R0 + sep*n):
    ///   H(R0) n ~= (g1 - g0) / sep.
    [[nodiscard]] static CurvatureObservation fromDimerRotationHvp(
        const Coord& R0, const Eigen::VectorXd& direction,
        const Eigen::VectorXd& grad0, const Eigen::VectorXd& grad1,
        double separation, double noise_variance = 1.0e-6);

    /// Construct a scalar directional curvature observation v^T H(R0) v = c.
    [[nodiscard]] static CurvatureObservation fromDirectionalCurvature(
        const Coord& R0, const Eigen::VectorXd& direction, double curvature,
        double noise_variance = 1.0e-6);
};

/// Scaled inverse-distance descriptor jet at geometry x along direction v:
///   q_k = phi_k(x) / l_k,   J_{k,c} = (d phi_k / d x_c) / l_k,
///   p = J * v,              Jv = D_v J,   s = Jv * v.
struct DescriptorJet {
    Eigen::VectorXd q;
    Eigen::MatrixXd J;
    Eigen::VectorXd p;
    Eigen::MatrixXd Jv;
    Eigen::VectorXd s;
};

/// Evaluate scaled descriptor value, Jacobian, and optional directional Hessian
/// for SexpatCF (supports isolated, moving+frozen, periodic MIC, cutoff, and
/// far-field configurations).
[[nodiscard]] DescriptorJet evaluateSexpatDescriptorJet(
    const Coord& R, const Eigen::VectorXd* direction, const SexpatCF& kernel);

/// Exact matrix-free Hermite covariance blocks for k(x, y) = sf2 *
/// exp(-||q(x)-q(y)||^2).
[[nodiscard]] double covEnergyCurvature(const DescriptorJet& left,
                                        const DescriptorJet& right, double sf2);

[[nodiscard]] Eigen::VectorXd covGradientCurvature(const DescriptorJet& left,
                                                   const DescriptorJet& right,
                                                   double sf2);

[[nodiscard]] double covCurvatureCurvature(const DescriptorJet& left,
                                           const DescriptorJet& right,
                                           double sf2);

[[nodiscard]] Eigen::RowVectorXd covEnergyHvp(const DescriptorJet& left,
                                              const DescriptorJet& right,
                                              double sf2);

[[nodiscard]] Eigen::MatrixXd covGradientHvp(const DescriptorJet& left,
                                             const DescriptorJet& right,
                                             double sf2);

[[nodiscard]] Eigen::MatrixXd covHvpHvp(const DescriptorJet& left,
                                        const DescriptorJet& right, double sf2);

[[nodiscard]] Eigen::RowVectorXd covCurvatureHvp(const DescriptorJet& left,
                                                 const DescriptorJet& right,
                                                 double sf2);

/// Assemble cross-covariance K([E; G](X), obs) in derivative-major Observation
/// layout: rows = N * (D + 1), cols = sum_j obs[j].channelCount().
[[nodiscard]] Eigen::MatrixXd assembleEgCurvatureCrossCovariance(
    const Coord& X_eg, const std::vector<CurvatureObservation>& observations,
    const SexpatCF& kernel);

/// Assemble cross-covariance K([E; G](X), obs) from pre-evaluated jets.
[[nodiscard]] Eigen::MatrixXd assembleEgCurvatureCrossCovariance(
    const std::vector<DescriptorJet>& eg_jets,
    const std::vector<DescriptorJet>& obs_jets,
    const std::vector<CurvatureObservationKind>& obs_kinds, double sf2);

/// Assemble self/cross-covariance K(left_obs, right_obs) between sets of
/// curvature/HVP observations.
[[nodiscard]] Eigen::MatrixXd assembleCurvatureCovariance(
    const std::vector<CurvatureObservation>& left_obs,
    const std::vector<CurvatureObservation>& right_obs, const SexpatCF& kernel);

/// Assemble self/cross-covariance K(left_obs, right_obs) from pre-evaluated
/// jets.
[[nodiscard]] Eigen::MatrixXd assembleCurvatureCovariance(
    const std::vector<DescriptorJet>& left_jets,
    const std::vector<CurvatureObservationKind>& left_kinds,
    const std::vector<DescriptorJet>& right_jets,
    const std::vector<CurvatureObservationKind>& right_kinds, double sf2);

/// Exact one-step lookahead variance-reduction score for a candidate (E, G)
/// oracle evaluation targeting curvature (and optionally gradient) channels at
/// a target geometry.
struct CurvatureAcquisitionScore {
    double curvature_variance_reduction = 0.0;
    double target_curvature_variance = 0.0;
    double gradient_variance_reduction = 0.0;
    double target_gradient_variance = 0.0;
    double total_score = 0.0;
};

/// Exact Schur-complement state attached to a factored [E; G] GP posterior.
struct CurvatureConditionedState {
    std::uint64_t base_factor_epoch = 0;
    std::vector<CurvatureObservation> observations;
    std::vector<DescriptorJet> obs_jets;
    std::vector<CurvatureObservationKind> obs_kinds;
    std::vector<DescriptorJet> train_eg_jets;
    Eigen::MatrixXd K_eg_obs;  // (N*(D+1) x M) normalized kernel units
    Eigen::MatrixXd W_eg;      // C_eg^-1 * K_eg_obs  (N*(D+1) x M)
    Eigen::MatrixXd schur;     // S = K_obs_obs + Sigma_obs - K_eg_obs^T W_eg
    Eigen::LLT<Eigen::MatrixXd> llt;  // Cholesky factor L_S of S
    Eigen::VectorXd gamma;            // S^-1 * (y_obs_norm - mu0_obs_norm) (M,)
    Eigen::VectorXd delta_alpha_eg;   // -W_eg * gamma  (N*(D+1),)
    double condition_number = 0.0;
    double y_scale = 1.0;
};

}  // namespace gpr

#endif  // GPR_ML_CURVATURECONDITIONING_H_
