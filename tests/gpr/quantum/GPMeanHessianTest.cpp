// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>
#include <limits>

#include "gpr/derivatives/DerivativeProvider.h"
#include "gpr/quantum/GPLineIntegralNEB.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
namespace derivatives = gpr::derivatives;
int main()
{
    try {
        constexpr double kFiniteDifferenceSafety = 32.0;
        constexpr double kAlgebraSafety = 256.0;
        int checks = 0;
        auto check = [&](bool value) {
            ++checks;
            if (!value)
                throw std::runtime_error("Mass GP Hessian check " +
                                         std::to_string(checks));
        };
        for (bool periodic: {false, true}) {
            gpr::AtomsConfiguration configuration;
            configuration.atoms_mov.type.resize(1, 2);
            configuration.atoms_mov.type.setZero();
            configuration.atoms_froz_active.positions.resize(1, 6);
            configuration.atoms_froz_active.positions << -3., 0., 0., 3., 0.,
                0.;
            configuration.atoms_froz_active.type.resize(1, 2);
            configuration.atoms_froz_active.type.setConstant(1);
            configuration.pairtype.resize(2, 2);
            configuration.pairtype << 0, 1, 1, -1;
            configuration.n_pt = 2;
            if (periodic) {
                configuration.cell[0] = 10.;
                configuration.cell[3] = 2.;
                configuration.cell[4] = 8.;
                configuration.cell[6] = 1.;
                configuration.cell[7] = 1.;
                configuration.cell[8] = 9.;
            }
            const gpr::geometry::PairBox box(configuration.cell);
            V masses(6), center(6);
            masses << 2., 2., 2., 5., 5., 5.;
            center << .2, .3, .4, -.1, .1, .2;
            MassMetric metric(masses, center);
            auto native = [&](const V& x) {
                double energy = 0;
                V gradient = V::Zero(6);
                for (int a = 0; a < 2; ++a) {
                    for (int b = a + 1; b < 2; ++b) {
                        const Eigen::Vector3d delta = box.displacement(
                            x.segment<3>(3 * b), x.segment<3>(3 * a));
                        const double r = delta.norm();
                        energy += 1 / r;
                        gradient.segment<3>(3 * a) -= delta / (r * r * r);
                        gradient.segment<3>(3 * b) += delta / (r * r * r);
                    }
                    for (double fixed: {-3., 3.}) {
                        const Eigen::Vector3d point(fixed, 0., 0.);
                        const Eigen::Vector3d delta =
                            box.displacement(point, x.segment<3>(3 * a));
                        const double r = delta.norm();
                        energy += 1 / r;
                        gradient.segment<3>(3 * a) -= delta / (r * r * r);
                    }
                }
                return PotentialEvaluation{energy, metric.gradient(gradient)};
            };
            V base(6);
            base << -.6, .25, .3, 1.1, .55, -.2;
            std::vector<V> points;
            std::vector<PotentialEvaluation> measured;
            for (int j = 0; j < 5; ++j) {
                V x = base;
                x[0] += .03 * (j - 2);
                x[2] += .007 * j;
                x[3] -= .02 * j;
                x[4] += .009 * j;
                points.push_back(metric.weighted(x));
                measured.push_back(native(x));
            }
            gpr::InputParameters parameters;
            parameters.jitter_sigma2.value = 1e-12;
            parameters.sigma2.value = 1e-12;
            parameters.magnSigma2.value = 1.;
            parameters.max_iter.value = 100;
            parameters.report_level.value = 0;
            parameters.optimization_alg.value = "SCG_opt";
            LineIntegralGPModel model(parameters, configuration, metric);
            model.refit(points, measured);
            V x = base;
            x[0] += .013;
            x[1] += .007;
            x[2] -= .011;
            x[3] += .009;
            x[4] -= .008;
            x[5] += .006;
            const V q = metric.weighted(x);
            const auto analytic = derivatives::makeAnalyticDerivativeProvider(
                [&model](const V& position) {
                    return model.prepareHessian(position);
                });
            const auto force = [&model](const V& position, V& value) {
                const auto evaluated = model.evaluate({position});
                if (evaluated.size() != 1 ||
                    evaluated.front().gradient.size() != position.size())
                    return false;
                value = -evaluated.front().gradient;
                return value.allFinite();
            };
            derivatives::FiniteDifferenceOptions fine_options;
            const auto finite_difference =
                derivatives::makeFiniteDifferenceForceProvider(force,
                                                               fine_options);
            derivatives::FiniteDifferenceOptions coarse_options = fine_options;
            coarse_options.relativeStep *= 2.0;
            const auto coarse_difference =
                derivatives::makeFiniteDifferenceForceProvider(force,
                                                               coarse_options);
            check(bool(analytic));
            check(bool(finite_difference));
            M matrix, finite_matrix, coarse_matrix;
            check(analytic.hessian(q, matrix));
            check(finite_difference.hessian(q, finite_matrix));
            check(coarse_difference.hessian(q, coarse_matrix));
            V force_at_q;
            check(force(q, force_at_q));
            const double eps = std::numeric_limits<double>::epsilon();
            const auto min_hessian_step = [&](const V& point) {
                double step = derivatives::finiteDifferenceCoordinateStep(
                    point, 0, fine_options);
                for (Eigen::Index col = 1; col < point.size(); ++col) {
                    step = std::min(step,
                                    derivatives::finiteDifferenceCoordinateStep(
                                        point, col, fine_options));
                }
                return step;
            };
            const auto richardson_hessian_tolerance =
                [&](const M& fine, const M& coarse, double force_norm,
                    const V& point) {
                    const double richardson_error =
                        (fine - coarse).stableNorm() / 3.0;
                    const double roundoff_floor =
                        eps * force_norm / min_hessian_step(point);
                    return kFiniteDifferenceSafety *
                           (richardson_error + roundoff_floor);
                };
            const double derivative_tolerance = richardson_hessian_tolerance(
                finite_matrix, coarse_matrix, force_at_q.stableNorm(), q);
            const double min_column_step = min_hessian_step(q);
            const double large_force_norm =
                matrix.stableNorm() /
                (fine_options.relativeStep * fine_options.relativeStep);
            check(richardson_hessian_tolerance(finite_matrix, finite_matrix,
                                               large_force_norm, q) >=
                  eps * large_force_norm / min_column_step);
            const M tiny_hessian = eps * matrix;
            check(richardson_hessian_tolerance(tiny_hessian, tiny_hessian, eps,
                                               V::Ones(q.size())) <
                  tiny_hessian.stableNorm());
            const double largestError = (matrix - finite_matrix).stableNorm();
            check(largestError <= derivative_tolerance);
            double secant_curvature = 0.0;
            for (std::size_t j = 1; j < points.size(); ++j) {
                const double span = (points[j] - points[0]).stableNorm();
                if (span > 0.0) {
                    secant_curvature =
                        std::max(secant_curvature,
                                 (measured[j].gradient - measured[0].gradient)
                                         .stableNorm() /
                                     span);
                }
            }
            const auto has_curvature_scale = [&](const M& candidate) {
                return candidate.stableNorm() >
                       std::sqrt(std::sqrt(eps)) * secant_curvature;
            };
            const auto is_analytic_symmetric = [&](const M& candidate) {
                return (candidate - candidate.transpose()).stableNorm() <=
                       kAlgebraSafety * eps * candidate.stableNorm();
            };
            check(has_curvature_scale(matrix));
            const double collapsed_norm =
                std::sqrt(std::sqrt(eps) * std::cbrt(eps)) * secant_curvature;
            check(!has_curvature_scale((collapsed_norm / matrix.stableNorm()) *
                                       matrix));
            check(is_analytic_symmetric(matrix));
            M skew_perturbed = matrix;
            skew_perturbed(0, 1) += 0.25 * derivative_tolerance;
            skew_perturbed(1, 0) -= 0.25 * derivative_tolerance;
            check(!is_analytic_symmetric(skew_perturbed));
            check((finite_matrix - finite_matrix.transpose()).stableNorm() <=
                  std::min(2.0 * derivative_tolerance,
                           std::cbrt(eps) * matrix.stableNorm()));
            const V direction = V::LinSpaced(6, .2, 1.3);
            V first, finite_action, coarse_action, doubled, zero;
            check(analytic.hessianVector(q, direction, first));
            check((matrix * direction - first).stableNorm() <=
                  kAlgebraSafety * eps * matrix.stableNorm() *
                      direction.stableNorm());
            check(finite_difference.hessianVector(q, direction, finite_action));
            check(coarse_difference.hessianVector(q, direction, coarse_action));
            const double direction_step =
                derivatives::finiteDifferenceDirectionStep(q, direction,
                                                           fine_options);
            const double action_tolerance =
                kFiniteDifferenceSafety *
                ((finite_action - coarse_action).stableNorm() / 3.0 +
                 (eps * force_at_q.stableNorm() / direction_step) *
                     direction.stableNorm());
            check((first - finite_action).stableNorm() <= action_tolerance);
            check(analytic.hessianVector(q, 2 * direction, doubled));
            const double algebra_tolerance =
                kAlgebraSafety * eps * first.stableNorm();
            check((doubled - 2 * first).stableNorm() <= algebra_tolerance);
            check(!analytic.hessianVector(q, V::Zero(6), zero));
            check(zero.size() == 0);
            check(!analytic.hessianVector(q, V::Zero(5), zero));
            V invalid = direction;
            invalid[0] = std::numeric_limits<double>::quiet_NaN();
            check(!analytic.hessianVector(q, invalid, zero));
            if (periodic) {
                V translated = x;
                translated[0] += 18.;
                translated[1] -= 8.;
                const V q_translated = metric.weighted(translated);
                V image;
                check(analytic.hessianVector(q_translated, direction, image));
                const double coordinate_amplification =
                    std::max(q.stableNorm(), q_translated.stableNorm()) /
                    q.stableNorm();
                const double image_tolerance = kAlgebraSafety * eps *
                                               coordinate_amplification *
                                               first.stableNorm();
                const auto analytic_images_agree = [&](const V& candidate,
                                                       const V& reference) {
                    return (candidate - reference).stableNorm() <=
                           image_tolerance;
                };
                check(analytic_images_agree(image, first));
                V drifted = image;
                drifted[0] += 0.5 * derivative_tolerance;
                check(!analytic_images_agree(drifted, first));
            }
            std::cout << "periodic=" << periodic
                      << " maximum_derivative_error=" << largestError
                      << " Hessian_norm=" << matrix.norm() << '\n';
        }
        std::cout << checks
                  << " posterior curvature, unequal masses, linearity and "
                     "periodic image checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
