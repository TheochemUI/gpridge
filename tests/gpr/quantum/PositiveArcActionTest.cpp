#include <iostream>

#include "gpr/quantum/HarmonicPathCorrection.h"
#include "gpr/quantum/PositiveArcAction.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
{
    try {
        M well(2, 2);
        well << 4., .3, .3, 9.;
        const PositiveArcAction action(well, 4., .064, {.4, .6});
        const double duration = .8, epsilon = 1e-5;
        std::vector<V> points{V((V(2) << .5, .2).finished()),
                              V((V(2) << -.3, .6).finished()),
                              V((V(2) << .2, .1).finished())};
        auto values = [&](const std::vector<V>& q) {
            std::vector<PotentialEvaluation> out;
            for (const auto& x: q)
                out.push_back(
                    {.5 * x.dot(well * x) + .01 * x.array().pow(4).sum(),
                     V(well * x + .04 * x.array().cube().matrix())});
            return out;
        };
        auto hessians = [&](const std::vector<V>& q) {
            std::vector<M> out;
            for (const auto& x: q) {
                M h = well;
                h.diagonal().array() += .12 * x.array().square();
                out.push_back(h);
            }
            return out;
        };
        const auto exact =
            action.evaluate(points, values(points), duration, hessians(points));
        M precision = M::Zero(6, 6);
        for (std::size_t j = 0; j < 3; ++j) {
            const auto next = (j + 1) % 3;
            const auto& link = exact.fluctuationSegments[j];
            precision.block(2 * j, 2 * j, 2, 2) += link.A;
            precision.block(2 * next, 2 * next, 2, 2) += link.rightEndpoint();
            precision.block(2 * j, 2 * next, 2, 2) -= link.L;
            precision.block(2 * next, 2 * j, 2, 2) -= link.L.transpose();
        }
        double forceError = 0, hessianError = 0, crossError = 0;
        for (std::size_t j = 0; j < 3; ++j)
            for (Eigen::Index k = 0; k < 2; ++k) {
                auto plus = points, minus = points;
                plus[j][k] += epsilon;
                minus[j][k] -= epsilon;
                const auto p = action.evaluate(plus, values(plus), duration),
                           m = action.evaluate(minus, values(minus), duration);
                forceError = std::max(
                    forceError, std::abs((p.action - m.action) / (2 * epsilon) -
                                         exact.gradient[j][k]));
                for (std::size_t l = 0; l < 3; ++l)
                    for (Eigen::Index a = 0; a < 2; ++a)
                        hessianError = std::max(
                            hessianError,
                            std::abs((p.gradient[l][a] - m.gradient[l][a]) /
                                         (2 * epsilon) -
                                     precision(2 * l + a, 2 * j + k)));
            }
        const auto p = action.evaluate(points, values(points),
                                       duration + epsilon),
                   m = action.evaluate(points, values(points),
                                       duration - epsilon);
        const double timeError = std::abs(
            (p.action - m.action) / (2 * epsilon) - exact.durationGradient);
        const double timeHessianError =
            std::abs((p.durationGradient - m.durationGradient) / (2 * epsilon) -
                     exact.durationHessian);
        for (std::size_t j = 0; j < 3; ++j)
            crossError = std::max(
                crossError, ((p.gradient[j] - m.gradient[j]) / (2 * epsilon) -
                             exact.durationCrossGradient[j])
                                .cwiseAbs()
                                .maxCoeff());
        if (forceError > 1e-7 || hessianError > 1e-7 || timeError > 1e-7 ||
            timeHessianError > 2e-6 || crossError > 1e-7)
            throw std::runtime_error(
                "Positive primitive action differs from independent coordinate "
                "or time differences");
        const auto greens = action.referenceModalGreen(duration);
        const Eigen::SelfAdjointEigenSolver<M> eig(well);
        std::vector<PotentialEvaluation> harmonic;
        for (const auto& q: points)
            harmonic.push_back({.5 * q.dot(well * q), V(well * q)});
        const auto reference = action.evaluate(points, harmonic, duration,
                                               std::vector<M>(3, well));
        M baseline = M::Zero(6, 6);
        for (std::size_t j = 0; j < 3; ++j) {
            const auto next = (j + 1) % 3;
            const auto& link = reference.fluctuationSegments[j];
            baseline.block(2 * j, 2 * j, 2, 2) += link.A;
            baseline.block(2 * next, 2 * next, 2, 2) += link.rightEndpoint();
            baseline.block(2 * j, 2 * next, 2, 2) -= link.L;
            baseline.block(2 * next, 2 * j, 2, 2) -= link.L.transpose();
        }
        const M inverse = baseline.ldlt().solve(M::Identity(6, 6));
        double greenError = 0;
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) {
                V diagonal(2);
                for (Eigen::Index k = 0; k < 2; ++k)
                    diagonal[k] = greens[k](i, j);
                greenError = std::max(
                    greenError, (inverse.block(2 * i, 2 * j, 2, 2) -
                                 eig.eigenvectors() * diagonal.asDiagonal() *
                                     eig.eigenvectors().transpose())
                                    .norm());
            }
        if (greenError > 1e-11)
            throw std::runtime_error(
                "Positive modal reference differs from the independent dense "
                "inverse");
        const PositiveArcAction strong(M::Constant(1, 1, 36.), 150., .064,
                                       std::vector<double>(16, 1. / 16));
        std::vector<V> q(17, V::Ones(1));
        q.front().setZero();
        q.back().setZero();
        std::vector<PotentialEvaluation> zero(17, {0., V::Zero(1)});
        const double positive = strong.evaluate(q, zero, 8.).action;
        const ArcTailAction residual(M::Constant(1, 1, 36.), 150., .064,
                                     std::vector<double>(16, 1. / 16));
        const double artifact = residual.evaluate(q, zero, 8.).action;
        if (positive < 0 || artifact >= 0)
            throw std::runtime_error(
                "Positive action does not distinguish the negative "
                "residual-quadrature artifact");
        std::cout << "force_error=" << forceError
                  << " Hessian_error=" << hessianError
                  << " time_error=" << timeError
                  << " time_Hessian_error=" << timeHessianError
                  << " cross_error=" << crossError
                  << " modal_Green_error=" << greenError
                  << " nonnegative_potential_action=" << positive
                  << " residual_split_action=" << artifact << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
