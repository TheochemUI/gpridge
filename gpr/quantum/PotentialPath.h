// SPDX-License-Identifier: MIT
#pragma once
#include <Eigen/Core>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace gpr::quantum {
struct PotentialEvaluation {
    double energy{};
    Eigen::VectorXd gradient;
};

/** Cartesian potential callbacks; gradients are derivatives, not forces. */
struct PathPotential {
    std::function<PotentialEvaluation(const Eigen::VectorXd&)> evaluate;
    std::function<Eigen::MatrixXd(const Eigen::VectorXd&)> hessian;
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
};

struct PathIteration {
    std::size_t iteration{}, evaluations{}, hessianEvaluations{};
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
    bool converged{}, fullStationarityQualified{},
        conditionalStationarityQualified{};
    std::string failure;
};

/** Uniform cyclic primitive action with trapezoidal physical endpoint values.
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
