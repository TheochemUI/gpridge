// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.

// Low-rank descriptor metric M = diag(l^{-2}) + U S U^T.
// U has orthonormal columns (Stiefel) and S is symmetric positive definite.
// rgmin keeps both manifolds inside its Rust core; the pinned C API does
// not expose a retraction, so the step below is the one this fit takes.

#ifndef GPR_ML_GP_DESCRIPTORMETRIC_H_
#define GPR_ML_GP_DESCRIPTORMETRIC_H_

#include <Eigen/Core>
#include <vector>

namespace gpr {

class SexpatCF;
class GaussianProcessRegression;
struct AtomsConfiguration;

enum class StiefelRetraction { Qr, Polar };
enum class SpdGeometry { LogEuclidean, AffineInvariant };

struct DescriptorMetricPoint {
    Eigen::MatrixXd U;
    Eigen::MatrixXd S;
    Eigen::MatrixXd momentum_U;
    Eigen::MatrixXd momentum_S;
    double trust_radius = 0.25;
    bool completion_accepted = false;
};

[[nodiscard]] bool lowRankMetricActive(const Eigen::MatrixXd& U,
                                       const Eigen::MatrixXd& S) noexcept;

[[nodiscard]] Eigen::MatrixXd stiefelProject(const Eigen::MatrixXd& U,
                                             const Eigen::MatrixXd& ambient);

[[nodiscard]] Eigen::MatrixXd stiefelRetract(const Eigen::MatrixXd& Y,
                                             StiefelRetraction retraction);

[[nodiscard]] Eigen::MatrixXd spdRiemannianGradient(
    const Eigen::MatrixXd& S, const Eigen::MatrixXd& euclidean,
    SpdGeometry geometry);

[[nodiscard]] Eigen::MatrixXd spdRetract(const Eigen::MatrixXd& S,
                                         const Eigen::MatrixXd& tangent,
                                         double step, SpdGeometry geometry);

void parallelTransportMomentum(DescriptorMetricPoint& point,
                               const Eigen::MatrixXd& U_new,
                               const Eigen::MatrixXd& S_new,
                               SpdGeometry geometry);

struct FeatureColumns {
    Eigen::MatrixXd q_left;
    Eigen::MatrixXd q_right;
    std::vector<Eigen::MatrixXd> j_left;
    std::vector<Eigen::MatrixXd> j_right;
    bool ok = false;
};

// Leading eigenvectors of the observed-gradient outer product in
// descriptor space. Each column of `cartesian_gradients` is one Cartesian
// coordinate and each row is one configuration. An empty result means the
// gradients do not determine a subspace.
[[nodiscard]] Eigen::MatrixXd activeSubspaceBasis(
    const FeatureColumns& frame, const Eigen::MatrixXd& cartesian_gradients,
    int rank);

[[nodiscard]] FeatureColumns descriptorFeatures(
    const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic,
                                          Eigen::Dynamic, Eigen::RowMajor>>&
        left,
    const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic,
                                          Eigen::Dynamic, Eigen::RowMajor>>&
        right,
    const AtomsConfiguration& configuration, double far_radius);

void lowRankSquaredDistance(const FeatureColumns& features,
                            const Eigen::MatrixXd& U, const Eigen::MatrixXd& S,
                            Eigen::MatrixXd& extra);

void lowRankDerivativeTerms(const FeatureColumns& features, int left_coord,
                            int right_coord, const Eigen::MatrixXd& U,
                            const Eigen::MatrixXd& S, Eigen::MatrixXd* d1,
                            Eigen::MatrixXd* d2, Eigen::MatrixXd* d12);

// Euclidean gradients of one squared-distance extra and of its Cartesian
// derivatives. Differentials are Frobenius: de = <grad_U, dU> + <grad_S, dS>.
struct LowRankDifferentials {
    Eigen::MatrixXd grad_U_e;
    Eigen::MatrixXd grad_S_e;
    std::vector<Eigen::MatrixXd> grad_U_d1;
    std::vector<Eigen::MatrixXd> grad_S_d1;
    std::vector<Eigen::MatrixXd> grad_U_d2;
    std::vector<Eigen::MatrixXd> grad_S_d2;
    std::vector<std::vector<Eigen::MatrixXd>> grad_U_d12;
    std::vector<std::vector<Eigen::MatrixXd>> grad_S_d12;
};

void lowRankDifferentialsAt(const Eigen::VectorXd& q_left,
                            const Eigen::VectorXd& q_right,
                            const Eigen::MatrixXd& J_left,
                            const Eigen::MatrixXd& J_right,
                            const Eigen::MatrixXd& U, const Eigen::MatrixXd& S,
                            int n_coord, double& extra,
                            Eigen::VectorXd& d1, Eigen::VectorXd& d2,
                            Eigen::MatrixXd& d12, LowRankDifferentials& grad);

[[nodiscard]] double negativeLogMarginalLikelihood(
    const Eigen::MatrixXd& kernel, const Eigen::VectorXd& targets,
    Eigen::VectorXd* alpha, Eigen::MatrixXd* inverse);

// A rank-k Nyström fill of `missing` is accepted only when it leaves the
// observed-channel mean and variance within `relative_tol` of the exact
// marginal. An inexact fill of an observed block is refused.
// Replace a weakly identified per-feature length with the low-rank marginal
// of M and the posterior mean of the lengths the data did identify.
void backfillLengthScales(Eigen::VectorXd& length, const Eigen::VectorXd& variance,
                          const std::vector<int>& pairtypes,
                          const Eigen::MatrixXd& U, const Eigen::MatrixXd& S);

[[nodiscard]] bool lowRankCompletionPreservesPrediction(
    const Eigen::MatrixXd& observed_kernel, const Eigen::VectorXd& targets,
    const Eigen::MatrixXd& cross, const Eigen::MatrixXd& missing_exact,
    const Eigen::MatrixXd& missing_completed, double noise,
    double relative_tol);

}  // namespace gpr

#endif
