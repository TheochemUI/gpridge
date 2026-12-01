// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Core>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#include "GaussianSegments.h"

namespace gpr::quantum {
struct PotentialEvaluation {
    double energy{};
    Eigen::VectorXd gradient;
};

/** Cartesian potential callbacks; gradients are derivatives, not forces. */
struct PathPotential {
    std::function<PotentialEvaluation(const Eigen::VectorXd&)> evaluate;
    std::function<Eigen::MatrixXd(const Eigen::VectorXd&)> hessian;
    // Optional physical-coordinate curvature for search steps only. Native
    // energy/gradient residuals determine acceptance and convergence. Retained
    // fluctuation links always use hessian or force differences instead.
    std::function<Eigen::MatrixXd(const Eigen::VectorXd&)> searchHessian;
    // Ordered physical-coordinate points, including the actual affine
    // endpoint. A calculator may distribute this batch across MPI groups.
    std::function<std::vector<PotentialEvaluation>(
        const std::vector<Eigen::VectorXd>&)>
        evaluateBatch;
};

/** q = sqrt(mass) * (x-origin), with one positive mass per degree of freedom.
 */
class MassMetric {
public:
    MassMetric(Eigen::VectorXd masses, Eigen::VectorXd origin);
    Eigen::VectorXd physical(const Eigen::VectorXd& q) const;
    Eigen::VectorXd weighted(const Eigen::VectorXd& x) const;
    Eigen::VectorXd gradient(const Eigen::VectorXd& physicalGradient) const;
    Eigen::MatrixXd hessian(const Eigen::MatrixXd& physicalHessian) const;
    Eigen::Index dimension() const noexcept
    {
        return roots_.size();
    }
    const Eigen::VectorXd& origin() const noexcept
    {
        return origin_;
    }
    const Eigen::VectorXd& roots() const noexcept
    {
        return roots_;
    }

private:
    Eigen::VectorXd roots_, origin_;
};

/** q_N = twist*q_0 + offset; twist is orthogonal in the mass metric. */
struct AffinePathBoundary {
    Eigen::MatrixXd twist;
    Eigen::VectorXd offset;
};
AffinePathBoundary physicalPathBoundary(const MassMetric& metric,
                                        const Eigen::MatrixXd& physicalLinear,
                                        const Eigen::VectorXd& translation);

struct PathConstraints {
    std::vector<Eigen::MatrixXd> normals;
    Eigen::VectorXd target;
};

enum class ReferenceDiscretization {
    SymmetricResidual,
    FrequencyFittedKinetic
};

struct PotentialPathOptions {
    double duration{1};
    double hbar{1};
    double forceTolerance{1e-7};
    double constraintTolerance{1e-10};
    double linearTolerance{1e-8};
    double maximumStep{0.1};
    double hessianStep{5e-5};
    double energyShift{};
    std::size_t maximumIterations{64};
    std::size_t maximumBacktracks{24};
    bool requireFullStationarity{true};
    // Empty selects the primitive action. SymmetricResidual uses a PSD bath;
    // FrequencyFittedKinetic accepts resolved negative reference directions.
    Eigen::MatrixXd harmonicReferenceHessian;
    ReferenceDiscretization referenceDiscretization{
        ReferenceDiscretization::SymmetricResidual};
    bool retainQuadratic{false};
    bool nativeJacobianRefinement{false};
    // Zero disables the native trial probe. A value in (0,1) accepts a
    // search step with this full native residual-norm contraction before
    // invoking native Jacobian refinement.
    double nativeJacobianProbeContraction{0};
};

struct PathIteration {
    std::size_t iteration{}, evaluations{}, hessianEvaluations{};
    std::size_t searchHessianEvaluations{};
    std::size_t batchEvaluations{};
    double action{}, fullForce{}, conditionalForce{}, constraintResidual{};
    double linearResidual{}, linearConstraintResidual{};
    Eigen::VectorXd normalForces, multipliers;
};

struct PotentialPathResult {
    std::vector<Eigen::VectorXd> path, physicalPath;
    std::vector<Eigen::VectorXd> fullGradient, conditionalGradient;
    std::vector<double> energies;
    std::vector<PathIteration> history;
    Eigen::VectorXd normalForces;
    double action{}, actionOverHbar{}, fullForce{}, conditionalForce{},
        endpointEnergy{};
    Eigen::VectorXd endpointGradient;
    double constraintResidual{}, maximumHessianAsymmetry{};
    std::size_t evaluations{}, hessianEvaluations{}, iterations{},
        acceptedSteps{};
    std::size_t searchHessianEvaluations{};
    std::size_t batchEvaluations{};
    bool converged{}, fullStationarityQualified{},
        conditionalStationarityQualified{};
    std::string failure;
    // If requested, these are Hessian links of this result's own mean action,
    // including its original per-link measure. Their evaluation is counted.
    std::vector<gaussian::Segment> fluctuationSegments;
};

/** Uniform cyclic action with trapezoidal physical residual endpoint values.
 * SymmetricResidual integrates a PSD reference kernel; FrequencyFittedKinetic
 * fits the untwisted harmonic trace while preserving stationary wells.
 * Cell and periodic-image semantics belong entirely to the potential callback.
 * Constraint columns are jointly orthonormal over all nodes; empty means none.
 * Returned force residuals are mass-coordinate action gradients divided by dt.
 * No phase volume, determinant or physical rate is inferred from convergence.
 */
PotentialPathResult optimizePotentialPath(
    const std::vector<Eigen::VectorXd>& initial, const MassMetric& metric,
    const PathPotential& potential, const AffinePathBoundary& boundary,
    const PathConstraints& constraints,
    const PotentialPathOptions& options = {});
}  // namespace gpr::quantum
