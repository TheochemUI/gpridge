#include <iostream>

#include "gpr/quantum/FixedTimeArc.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
{
    try {
        const std::size_t n = 5;
        const double radius = .005;
        M well = M::Zero(2, 2);
        well.diagonal() << 1., 4.;
        const ArcTailAction action(well, 150., .05,
                                   std::vector<double>(n - 1, .25));
        std::vector<V> initial(n, V((V(2) << 0., 1.).finished()));
        PathConstraints constraint;
        constraint.target = V::Zero(1);
        constraint.normals.assign(n, M::Zero(2, 1));
        for (auto& normal: constraint.normals)
            normal(0, 0) = 1. / std::sqrt(double(n));
        std::size_t queried = 0, hessians = 0;
        ArcTailPotential potential;
        potential.evaluate = [&](const std::vector<V>& q) {
            queried += q.size();
            std::vector<PotentialEvaluation> result;
            for (const auto& point: q)
                result.push_back(
                    {.5 * point.dot(well * point), V(well * point)});
            return result;
        };
        potential.searchHessians = [&](const std::vector<V>& q) {
            hessians += q.size();
            return std::vector<M>(q.size(), well);
        };
        auto options = fixedTimeArcOptions();
        options.forceTolerance = 1e-10;
        options.maximumStep = .1;
        options.maximumIterations = 64;
        const auto result = optimizeFixedTimeArc(
            action, initial, 4., constraint, potential, options, {}, radius);
        double maximum = 0;
        for (std::size_t j = 0; j < n; ++j)
            maximum = std::max(maximum, (result.path[j] - initial[j]).norm());
        if (std::abs(maximum - radius) > 1e-14 || result.converged ||
            result.fullForce <= options.forceTolerance ||
            result.constraintResidual > 1e-12 || result.acceptedSteps != 1 ||
            queried != 2 * n || hessians != n ||
            result.searchHessianEvaluations != n ||
            result.failure !=
                "Fixed-time arc proposal reaches its trust boundary")
            throw std::runtime_error(
                "Fixed-time proposal does not stop at its bounded affine trust "
                "region");
        std::cout << "trust_radius=" << radius
                  << " measured_displacement=" << maximum
                  << " native_values=" << queried
                  << " search_hessians=" << hessians
                  << " accepted_steps=" << result.acceptedSteps << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
