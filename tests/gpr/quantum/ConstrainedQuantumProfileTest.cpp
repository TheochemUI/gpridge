// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <functional>
#include <iostream>
#include <limits>
#include <numbers>

#include "gpr/quantum/ConstrainedQuantumProfile.h"
#include "gpr/quantum/GaussianTwistedTrace.h"

using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
using Links = std::vector<gaussian::Segment>;

namespace {
Links exactLinks(const M& curvature, double period, std::size_t beads)
{
    return Links(beads, gaussian::exactSegment(curvature, period / beads));
}
M denseKernel(const Links& links)
{
    const auto n = links.size();
    const Eigen::Index d = links.front().A.rows();
    M result = M::Zero(n * d, n * d);
    for (std::size_t j = 0; j < n; ++j) {
        const auto next = (j + 1) % n;
        result.block(j * d, j * d, d, d) += links[j].A;
        result.block(next * d, next * d, d, d) += links[j].rightEndpoint();
        result.block(j * d, next * d, d, d) -= links[j].L;
        result.block(next * d, j * d, d, d) -= links[j].L.transpose();
    }
    return result;
}
gaussian::TwistedRestrictedResult restricted(const Links& links,
                                             const M& covectors)
{
    Eigen::HouseholderQR<M> qr(covectors);
    const M normals =
        qr.householderQ() * M::Identity(covectors.rows(), covectors.cols());
    const auto d = links.front().A.rows();
    return gaussian::restrictedTraceDeterminant(links, M::Identity(d, d),
                                                normals);
}
double conditionalAction(const M& kernel, const M& covectors, const V& target)
{
    const M response = kernel.ldlt().solve(covectors);
    const M inverse = covectors.transpose() * response;
    const V point = response * inverse.llt().solve(target);
    return .5 * point.dot(kernel * point);
}
M harmonicCovariance(const M& curvature, double period, double hbar)
{
    Eigen::SelfAdjointEigenSolver<M> eigen(curvature);
    V weights = eigen.eigenvalues().array().sqrt();
    for (Eigen::Index j = 0; j < weights.size(); ++j)
        weights[j] =
            hbar / (2. * weights[j] * std::tanh(.5 * period * weights[j]));
    return eigen.eigenvectors() * weights.asDiagonal() *
           eigen.eigenvectors().transpose();
}
double harmonicLogTrace(const M& curvature, double period)
{
    Eigen::SelfAdjointEigenSolver<M> eigen(curvature);
    double result = 0.;
    for (const double value: eigen.eigenvalues())
        result -= std::log(2. * std::sinh(.5 * period * std::sqrt(value)));
    return result;
}
}  // namespace

int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool value, const char* message) {
            ++checks;
            if (!value) throw std::runtime_error(message);
        };
        auto near = [&](double actual, double expected, const char* message) {
            check(std::isfinite(actual) &&
                      std::abs(actual - expected) <=
                          2e-10 * std::max(1., std::abs(expected)),
                  message);
        };
        auto rejects = [&](const std::function<void()>& call,
                           const char* message) {
            bool rejected = false;
            try {
                call();
            } catch (const std::exception&) {
                rejected = true;
            }
            check(rejected, message);
        };

        const M curvature = (M(2, 2) << 1.69, .21, .21, .64).finished();
        const double beta = 2.3, hbar = .8, period = beta * hbar;
        const M covariance = harmonicCovariance(curvature, period, hbar);
        const double logTrace = harmonicLogTrace(curvature, period);
        const V direction = (V(2) << 1.2, -.4).finished();
        const double target = .37, referenceTarget = -.13;
        const double variance = direction.dot(covariance * direction);
        const double expectedFreeEnergy =
            (target * target - referenceTarget * referenceTarget) /
            (2. * beta * variance);

        for (const std::size_t beads: {4, 7, 12}) {
            const auto links = exactLinks(curvature, period, beads);
            const M kernel = denseKernel(links);
            V covector = V::Zero(2 * beads);
            covector.segment(2, 2) = direction;
            const M columns = covector;
            const auto transverse = restricted(links, columns);
            const double action =
                conditionalAction(kernel, columns, V::Constant(1, target));
            const double referenceAction = conditionalAction(
                kernel, columns, V::Constant(1, referenceTarget));
            const auto branch = affineConstrainedQuantumBandBranch(
                action, transverse, covector);
            const auto reference = affineConstrainedQuantumBandBranch(
                referenceAction, transverse, covector);
            const double actual =
                logConstrainedQuantumBandWeight({branch}, beta, hbar);
            const double expected =
                logTrace - .5 * std::log(2. * std::numbers::pi * variance) -
                target * target / (2. * variance);
            near(actual, expected,
                 "Coupled harmonic marked-bead density must match the exact "
                 "thermal marginal");
            near(gaussian::traceDeterminant(links, M::Identity(2, 2))
                     .logPositiveTrace(),
                 logTrace, "Exact links must preserve the harmonic trace");
            near(constrainedQuantumBandFreeEnergyDifference(
                     actual,
                     logConstrainedQuantumBandWeight({reference}, beta, hbar),
                     beta),
                 expectedFreeEnergy,
                 "Density ratio must produce its declared free energy");

            auto first = branch, second = branch;
            first.quadratureWeight = .25;
            second.quadratureWeight = .75;
            near(logConstrainedQuantumBandWeight({first, second}, beta, hbar),
                 actual, "Explicit branch quadrature must preserve unit mass");
            first.quadratureWeight = second.quadratureWeight = 1.;
            near(logConstrainedQuantumBandWeight({first, second}, beta, hbar),
                 actual + std::log(2.),
                 "Two positive contributions must add before taking a log");

            for (const double scale: {-3.2, 4.7}) {
                const V scaled = scale * covector;
                const auto scaledTransverse = restricted(links, M(scaled));
                const auto scaledBranch = affineConstrainedQuantumBandBranch(
                    action, scaledTransverse, scaled);
                const auto scaledReference = affineConstrainedQuantumBandBranch(
                    referenceAction, scaledTransverse, scaled);
                const double scaledLog =
                    logConstrainedQuantumBandWeight({scaledBranch}, beta, hbar);
                near(scaledLog, actual - std::log(std::abs(scale)),
                     "A scaled physical coordinate must retain its delta "
                     "Jacobian");
                near(constrainedQuantumBandFreeEnergyDifference(
                         scaledLog,
                         logConstrainedQuantumBandWeight({scaledReference},
                                                         beta, hbar),
                         beta),
                     expectedFreeEnergy,
                     "Free energy differences must be invariant to a "
                     "consistent coordinate rescaling");
            }

            const V normal = covector / covector.norm();
            const M fullInverse =
                kernel.ldlt().solve(M::Identity(kernel.rows(), kernel.cols()));
            const V response = fullInverse * covector;
            const M conditionalCovariance =
                hbar * (fullInverse - response * response.transpose() /
                                          covector.dot(response));
            const auto projected =
                gaussian::restrictedTraceCovarianceProjection(
                    links, M::Identity(2, 2), M(normal),
                    M::Identity(kernel.rows(), kernel.cols()), hbar);
            check((projected.covariance - conditionalCovariance).norm() < 2e-10,
                  "Physical whole-band covariance must equal hbar times the "
                  "constrained action inverse");
            check(projected.covariance.block(0, 4, 2, 2).norm() > 1e-3,
                  "Physical fluctuations must retain coupling across beads");

            first = branch;
            first.action -= 2000. * hbar;
            second = branch;
            second.action += 2000. * hbar;
            near(logConstrainedQuantumBandWeight({first, second}, beta, hbar),
                 actual + 2000.,
                 "Branch summation must remain stable for separated log "
                 "weights");
        }

        // The sampled centroid of a primitive harmonic action has the exact
        // classical centroid variance, although its partition trace depends on
        // N.
        for (const double quantum: {.6, 1.7})
            for (const std::size_t beads: {4, 9, 18}) {
                const double inverseTemperature = 1.9, omega = 1.3, value = .4;
                const double step = inverseTemperature * quantum / beads;
                gaussian::Segment link;
                link.A =
                    M::Constant(1, 1, 1. / step + .5 * step * omega * omega);
                link.L = M::Constant(1, 1, 1. / step);
                link.duration = step;
                link.logDetL = -std::log(step);
                const Links links(beads, link);
                const V centroid = V::Constant(beads, 1. / double(beads));
                const auto transverse = restricted(links, M(centroid));
                const double action = .5 * inverseTemperature * quantum *
                                      omega * omega * value * value;
                const auto branch = affineConstrainedQuantumBandBranch(
                    action, transverse, centroid);
                const auto origin = affineConstrainedQuantumBandBranch(
                    0., transverse, centroid);
                const double finiteLogTrace = -std::log(
                    2. * std::sinh(beads * std::asinh(.5 * step * omega)));
                const double expected =
                    finiteLogTrace +
                    .5 * std::log(inverseTemperature * omega * omega /
                                  (2. * std::numbers::pi)) -
                    .5 * inverseTemperature * omega * omega * value * value;
                const double actual = logConstrainedQuantumBandWeight(
                    {branch}, inverseTemperature, quantum);
                near(actual, expected,
                     "Primitive harmonic centroid density must include its "
                     "finite-action trace and physical centroid measure");
                near(branch.logCoareaJacobian, .5 * std::log(double(beads)),
                     "Centroid coarea must retain the square-root bead factor");
                near(constrainedQuantumBandFreeEnergyDifference(
                         actual,
                         logConstrainedQuantumBandWeight(
                             {origin}, inverseTemperature, quantum),
                         inverseTemperature),
                     .5 * omega * omega * value * value,
                     "Harmonic centroid free energy must retain the potential "
                     "curvature for every hbar and bead count");
            }

        const auto links = exactLinks(curvature, period, 7);
        const M kernel = denseKernel(links);
        M joint = M::Zero(kernel.rows(), 2);
        joint(0, 0) = joint(1, 1) = 1.;
        const auto jointTransverse = restricted(links, joint);
        const double fixed = .23;
        const double conditionalMean =
            covariance(1, 0) / covariance(0, 0) * fixed;
        const double conditionalVariance =
            covariance(1, 1) -
            covariance(1, 0) * covariance(0, 1) / covariance(0, 0);
        const double jointWeight =
            std::sqrt(std::numbers::pi * conditionalVariance / 2.) *
            std::exp(.5);
        std::vector<ConstrainedQuantumBandBranch> family;
        for (const double sign: {-1., 1.}) {
            const V targets =
                (V(2) << fixed,
                 conditionalMean + sign * std::sqrt(conditionalVariance))
                    .finished();
            family.push_back(constrainedQuantumBandBranch(
                conditionalAction(kernel, joint, targets), jointTransverse, 1,
                1, jointWeight, 0.));
        }
        V marked = V::Zero(kernel.rows());
        marked[0] = 1.;
        const auto markedTransverse = restricted(links, M(marked));
        const auto markedBranch = affineConstrainedQuantumBandBranch(
            conditionalAction(kernel, M(marked), V::Constant(1, fixed)),
            markedTransverse, marked);
        near(logConstrainedQuantumBandWeight(family, beta, hbar),
             logConstrainedQuantumBandWeight({markedBranch}, beta, hbar),
             "Explicit coupled joint-chart quadrature must reproduce the "
             "one-coordinate band density");

        const M lower = covariance.llt().matrixL();
        const double fullWeight = .5 * std::numbers::pi *
                                  std::sqrt(covariance.determinant()) *
                                  std::exp(1.);
        family.clear();
        for (const double x: {-1., 1.})
            for (const double y: {-1., 1.}) {
                const V targets = lower * (V(2) << x, y).finished();
                family.push_back(constrainedQuantumBandBranch(
                    conditionalAction(kernel, joint, targets), jointTransverse,
                    0, 2, fullWeight, 0.));
            }
        near(logConstrainedQuantumBandWeight(family, beta, hbar), logTrace,
             "Explicit integration of all retained band coordinates must "
             "recover the coupled harmonic trace");

        const auto valid = markedBranch;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double infinity = std::numeric_limits<double>::infinity();
        rejects([&] { logConstrainedQuantumBandWeight({}, beta, hbar); },
                "An empty branch family must be refused");
        for (const double invalid: {0., -1., nan, infinity}) {
            rejects(
                [&] {
                    logConstrainedQuantumBandWeight({valid}, invalid, hbar);
                },
                "Invalid beta must be refused");
            rejects(
                [&] {
                    logConstrainedQuantumBandWeight({valid}, beta, invalid);
                },
                "Invalid hbar must be refused");
            rejects(
                [&] {
                    auto branch = valid;
                    branch.quadratureWeight = invalid;
                    logConstrainedQuantumBandWeight({branch}, beta, hbar);
                },
                "Invalid quadrature weight must be refused");
        }
        rejects(
            [&] {
                auto branch = valid;
                branch.action = nan;
                logConstrainedQuantumBandWeight({branch}, beta, hbar);
            },
            "A nonfinite action must be refused");
        rejects(
            [&] {
                auto branch = valid;
                branch.logCoareaJacobian = infinity;
                logConstrainedQuantumBandWeight({branch}, beta, hbar);
            },
            "A nonfinite coarea must be refused");
        rejects(
            [&] {
                auto branch = valid;
                branch.fluctuations.duration *= .5;
                logConstrainedQuantumBandWeight({branch}, beta, hbar);
            },
            "A kernel with a different imaginary-time period must be refused");
        rejects(
            [&] {
                constrainedQuantumBandBranch(valid.action, valid.fluctuations,
                                             1, 1, 1., 0.);
            },
            "Every integrated chart dimension must be declared consistently");
        rejects(
            [&] {
                affineConstrainedQuantumBandBranch(0., jointTransverse, marked);
            },
            "An unintegrated extra plane cannot masquerade as an affine "
            "density");
        rejects(
            [&] {
                const V zero = V::Zero(marked.size());
                affineConstrainedQuantumBandBranch(0., markedTransverse, zero);
            },
            "A zero physical covector must be refused");
        rejects(
            [&] {
                M dependent = joint;
                dependent.col(1) = dependent.col(0);
                affineConstrainedQuantumBandBranch(0., jointTransverse,
                                                   dependent);
            },
            "Dependent physical constraints must be refused");
        rejects(
            [&] {
                auto branch = valid;
                branch.physicalCodimension = 0;
                branch.integratedChartDimensions = 1;
                logConstrainedQuantumBandWeight({valid, branch}, beta, hbar);
            },
            "Different physical density dimensions cannot be combined");
        rejects(
            [&] {
                const auto otherLinks = exactLinks(curvature, period, 4);
                V other = V::Zero(8);
                other[0] = 1.;
                const auto branch = affineConstrainedQuantumBandBranch(
                    0., restricted(otherLinks, M(other)), other);
                logConstrainedQuantumBandWeight({valid, branch}, beta, hbar);
            },
            "Different full-band dimensions cannot be combined");

        for (const double curvatureValue: {-.25, 0.}) {
            M physical = M::Identity(2, 2);
            physical(0, 0) = curvatureValue;
            const double badPeriod = .8;
            const auto badLinks = exactLinks(physical, badPeriod, 5);
            V positiveCoordinate = V::Zero(10);
            positiveCoordinate[1] = 1.;
            const auto bad = affineConstrainedQuantumBandBranch(
                0., restricted(badLinks, M(positiveCoordinate)),
                positiveCoordinate);
            rejects(
                [&] {
                    logConstrainedQuantumBandWeight({bad}, badPeriod / hbar,
                                                    hbar);
                },
                "Negative or unresolved physical transverse modes must be "
                "refused");
        }
        rejects(
            [&] { constrainedQuantumBandFreeEnergyDifference(nan, 0., beta); },
            "A nonfinite band logarithm must be refused");
        rejects([&] { constrainedQuantumBandFreeEnergyDifference(0., 0., 0.); },
                "A nonpositive free-energy beta must be refused");

        std::cout << checks
                  << " coupled positive band, finite-action density, "
                     "physical covariance and explicit chart checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
