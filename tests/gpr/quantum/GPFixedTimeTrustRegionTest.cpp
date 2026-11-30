#include <iostream>

#include "gpr/quantum/GPArcTailOptimizer.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
struct Model {
    M well;
    void addObservations(const std::vector<V>&,
                         const std::vector<PotentialEvaluation>&)
    {
    }
    void refit(const std::vector<V>&, const std::vector<PotentialEvaluation>&)
    {
    }
    std::vector<PotentialEvaluation> evaluate(const std::vector<V>& q)
    {
        std::vector<PotentialEvaluation> result;
        for (const auto& point: q)
            result.push_back({.5 * point.dot(well * point), V(well * point)});
        return result;
    }
    std::function<bool(const V&, V&)> prepareHessian(const V&)
    {
        return [this](const V& direction, V& result) {
            result = well * direction;
            return true;
        };
    }
};
int main()
{
    try {
        const std::size_t n = 5;
        const double radius = .005;
        Model model;
        model.well = M::Zero(2, 2);
        model.well.diagonal() << 1., 4.;
        const ArcTailAction action(model.well, 150., .05,
                                   std::vector<double>(n - 1, .25));
        std::vector<V> initial(n, V((V(2) << 0., 1.).finished()));
        PathConstraints constraint;
        constraint.target = V::Zero(1);
        constraint.normals.assign(n, M::Zero(2, 1));
        for (auto& normal: constraint.normals)
            normal(0, 0) = 1. / std::sqrt(double(n));
        ArcTailPotential potential;
        std::size_t nativeValues = 0;
        potential.evaluate = [&](const auto& q) {
            nativeValues += q.size();
            return model.evaluate(q);
        };
        potential.searchHessians = [&](const auto& q) {
            return std::vector<M>(q.size(), model.well);
        };
        GPArcTailOptions options;
        options.fixedTimeQuadrature = true;
        options.native = fixedTimeArcOptions();
        options.maximumOuterIterations = 1;
        options.maximumAttempts = 1;
        options.innerIterations = 64;
        options.maximumProposalDisplacement = radius;
        options.native.maximumStep = .1;
        const auto result = optimizeGPArcTail(action, initial, 4., constraint,
                                              potential, model, options);
        double maximum = 0;
        for (std::size_t j = 0; j < n; ++j)
            maximum =
                std::max(maximum, (result.native.path[j] - initial[j]).norm());
        std::cout << "surrogate_hessians=" << result.surrogateHessianEvaluations
                  << " surrogate_hessian_actions="
                  << result.surrogateHessianActions
                  << " native_values=" << nativeValues
                  << " displacement=" << maximum
                  << " accepted_steps=" << result.native.acceptedSteps << '\n';
        if (std::abs(maximum - radius) > 1e-14 ||
            result.native.acceptedSteps != 1 || nativeValues != 2 * n ||
            result.surrogateHessianEvaluations != n ||
            result.surrogateHessianActions != 2 * n ||
            result.rejectedProposals != 0)
            throw std::runtime_error(
                "GP fixed-time optimizer computes curvature beyond its native "
                "proposal trust region");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
