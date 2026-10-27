// SPDX-License-Identifier: MIT
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <iostream>
#include <stdexcept>

#include "gpr/quantum/ReducedGaussianGLE.h"
#include "gpr/quantum/SaddleFamilyRate.h"

using M = Eigen::MatrixXd;
using namespace gpr::quantum;

int main()
{
    try {
        std::size_t checks = 0;
        const auto check = [&](bool condition, const char* message) {
            ++checks;
            if (!condition) throw std::runtime_error(message);
        };
        {
            constexpr Eigen::Index segmentCount = 4;
            M activeBasis(2, 1);
            activeBasis << 1., 0.;
            std::vector<gaussian::Segment> links;
            for (Eigen::Index j = 0; j < segmentCount; ++j) {
                M hessian(2, 2);
                hessian << 1.1 + .12 * j, .18 - .01 * j, .18 - .01 * j,
                    2.2 + .08 * j;
                links.push_back(
                    gaussian::exactSegment(hessian, .21 + .025 * j));
            }
            const auto reducedPath =
                reduceGaussianSegmentsGLE(links, activeBasis);
            const auto fullPath =
                gaussian::traceDeterminant(links, M::Identity(2, 2));
            const auto reducedTrace =
                reducedGaussianSegmentGLETrace(reducedPath);
            check(std::abs(fullPath.logPositiveTrace() -
                           reducedTrace.logPositiveTrace()) < 2e-10,
                  "Nonuniform segment Schur elimination preserves the full "
                  "Gaussian trace");
            Eigen::VectorXd phaseNormal =
                Eigen::VectorXd::Zero(segmentCount * 2);
            phaseNormal.segment(0, 2) << .5, 0.;
            phaseNormal.segment(2, 2) << .5, 0.;
            phaseNormal.segment(4, 2) << .5, 0.;
            phaseNormal.segment(6, 2) << .5, 0.;
            const auto directRestricted = gaussian::restrictedTraceDeterminant(
                links, M::Identity(2, 2), phaseNormal);
            const auto reducedRestricted =
                reducedGaussianSegmentGLERestrictedTrace(reducedPath,
                                                         phaseNormal);
            check(directRestricted.logAbsNormalizedDet.has_value() &&
                      reducedRestricted.logAbsNormalizedDet.has_value() &&
                      std::abs(*directRestricted.logAbsNormalizedDet -
                               *reducedRestricted.logAbsNormalizedDet) < 2e-10,
                  "Nonuniform segment Schur elimination preserves a retained "
                  "phase-plane determinant");
            check(directRestricted.inertia.negative ==
                          reducedRestricted.inertia.negative &&
                      directRestricted.inertia.zero ==
                          reducedRestricted.inertia.zero &&
                      directRestricted.inertia.positive ==
                          reducedRestricted.inertia.positive,
                  "Nonuniform segment Schur elimination preserves restricted "
                  "inertia");
            ++checks;
        }
        constexpr Eigen::Index beads = 5, active = 2, bath = 2;
        constexpr double step = .37;
        M e(bath, bath), c(active, bath);
        e << 2.1, .23, .23, 1.4;
        c << .32, -.17, .11, .26;
        std::vector<M> a;
        for (Eigen::Index j = 0; j < beads; ++j) {
            M block(active, active);
            block << -.5 + .025 * j, .03, .03, 1.2 + .07 * j;
            a.push_back(block);
        }

        const auto reduced = reducePeriodicGaussianGLE(a, c, e, step);
        const Eigen::Index fullDimension = beads * (active + bath);
        const Eigen::Index bathDimension = beads * bath;
        M full = M::Zero(fullDimension, fullDimension);
        Eigen::LLT<M> eFactor(e);
        check(eFactor.info() == Eigen::Success,
              "Reference bath factorization succeeds");
        const M staticCoupling = c * eFactor.solve(c.transpose());
        for (Eigen::Index j = 0; j < beads; ++j) {
            const Eigen::Index x = j * (active + bath), y = x + active;
            full.block(x, x, active, active) += step * (a[j] + staticCoupling);
            full.block(x, y, active, bath) -= step * c;
            full.block(y, x, bath, active) -= step * c.transpose();
            full.block(y, y, bath, bath) += step * e;
            full.block(x, x, active, active).diagonal().array() += 2. / step;
            full.block(y, y, bath, bath).diagonal().array() += 2. / step;
            const Eigen::Index next = ((j + 1) % beads) * (active + bath);
            full.block(x, next, active, active).diagonal().array() -= 1. / step;
            full.block(next, x, active, active).diagonal().array() -= 1. / step;
            full.block(y, next + active, bath, bath).diagonal().array() -=
                1. / step;
            full.block(next + active, y, bath, bath).diagonal().array() -=
                1. / step;
        }
        M pxx = M::Zero(beads * active, beads * active);
        M pxy = M::Zero(beads * active, bathDimension);
        M pyy = M::Zero(bathDimension, bathDimension);
        for (Eigen::Index j = 0; j < beads; ++j) {
            const Eigen::Index x = j * (active + bath), y = x + active;
            pxx.block(j * active, j * active, active, active) =
                full.block(x, x, active, active);
            pxy.block(j * active, j * bath, active, bath) =
                full.block(x, y, active, bath);
            pyy.block(j * bath, j * bath, bath, bath) =
                full.block(y, y, bath, bath);
            const Eigen::Index next = ((j + 1) % beads) * (active + bath);
            pxx.block(j * active, ((j + 1) % beads) * active, active, active) =
                full.block(x, next, active, active);
            pxx.block(((j + 1) % beads) * active, j * active, active, active) =
                full.block(next, x, active, active);
            pyy.block(j * bath, ((j + 1) % beads) * bath, bath, bath) =
                full.block(y, next + active, bath, bath);
            pyy.block(((j + 1) % beads) * bath, j * bath, bath, bath) =
                full.block(next + active, y, bath, bath);
        }
        const M directSchur = pxx - pxy * pyy.ldlt().solve(pxy.transpose());
        check((directSchur - reduced.effectiveHessian).norm() < 1e-11,
              "Finite-bead GLE equals the direct full-coordinate Schur "
              "complement");

        const auto spectrum = [](const M& matrix) {
            Eigen::SelfAdjointEigenSolver<M> eig(matrix,
                                                 Eigen::EigenvaluesOnly);
            if (eig.info() != Eigen::Success)
                throw std::runtime_error("Control eigensolve fails");
            double logabs = 0.;
            Eigen::Index negative = 0;
            for (double value: eig.eigenvalues()) {
                if (std::abs(value) < 1e-12)
                    throw std::runtime_error("Control has an unresolved mode");
                logabs += std::log(std::abs(value));
                negative += value < 0.;
            }
            return std::pair<double, Eigen::Index>{logabs, negative};
        };

        M linkFactor(4, 4);
        linkFactor << 1.4, .12, -.08, .03, .0, 1.1, .16, -.05, .0, .0, 1.3, .09,
            .0, .0, .0, 1.2;
        const M kineticLink = linkFactor.transpose() * linkFactor;
        const M activeLink = kineticLink.topLeftCorner(active, active);
        const M activeBathLink = kineticLink.topRightCorner(active, bath);
        const M bathLink = kineticLink.bottomRightCorner(bath, bath);
        const auto matrixLinked = reducePeriodicGaussianGLE(
            a, c, e, activeLink, activeBathLink, bathLink, step);
        const Eigen::Index matrixFullDimension = beads * (active + bath);
        const Eigen::Index matrixActiveDimension = beads * active;
        const Eigen::Index matrixBathDimension = beads * bath;
        M matrixFull = M::Zero(matrixFullDimension, matrixFullDimension);
        for (Eigen::Index j = 0; j < beads; ++j) {
            const Eigen::Index x = j * (active + bath), y = x + active;
            matrixFull.block(x, x, active, active) += step * a[j];
            matrixFull.block(x, y, active, bath) += step * c;
            matrixFull.block(y, x, bath, active) += step * c.transpose();
            matrixFull.block(y, y, bath, bath) += step * e;
            matrixFull.block(x, x, active + bath, active + bath) +=
                2. * kineticLink;
            const Eigen::Index next = ((j + 1) % beads) * (active + bath);
            matrixFull.block(x, next, active + bath, active + bath) -=
                kineticLink;
            matrixFull.block(next, x, active + bath, active + bath) -=
                kineticLink.transpose();
        }
        M matrixPxx = M::Zero(matrixActiveDimension, matrixActiveDimension);
        M matrixPxy = M::Zero(matrixActiveDimension, matrixBathDimension);
        M matrixPyy = M::Zero(matrixBathDimension, matrixBathDimension);
        for (Eigen::Index j = 0; j < beads; ++j) {
            const Eigen::Index next = (j + 1) % beads;
            const Eigen::Index x = j * (active + bath), y = x + active;
            const Eigen::Index xn = next * (active + bath), yn = xn + active;
            matrixPxx.block(j * active, j * active, active, active) =
                matrixFull.block(x, x, active, active);
            matrixPxy.block(j * active, j * bath, active, bath) =
                matrixFull.block(x, y, active, bath);
            matrixPyy.block(j * bath, j * bath, bath, bath) =
                matrixFull.block(y, y, bath, bath);
            matrixPxx.block(j * active, next * active, active, active) =
                matrixFull.block(x, xn, active, active);
            matrixPxx.block(next * active, j * active, active, active) =
                matrixFull.block(xn, x, active, active);
            matrixPxy.block(j * active, next * bath, active, bath) +=
                matrixFull.block(x, yn, active, bath);
            matrixPxy.block(next * active, j * bath, active, bath) +=
                matrixFull.block(xn, y, active, bath);
            matrixPyy.block(j * bath, next * bath, bath, bath) =
                matrixFull.block(y, yn, bath, bath);
            matrixPyy.block(next * bath, j * bath, bath, bath) =
                matrixFull.block(yn, y, bath, bath);
        }
        const M matrixSchur =
            matrixPxx -
            matrixPxy * matrixPyy.ldlt().solve(matrixPxy.transpose());
        check((matrixSchur - matrixLinked.effectiveHessian).norm() < 2e-11,
              "Matrix kinetic links reproduce the explicit full-coordinate "
              "Schur complement");
        check(std::abs(spectrum(matrixFull).first -
                       matrixLinked.fullLogAbsDeterminant) < 2e-10,
              "Matrix kinetic link bath and active determinants recover the "
              "full determinant");
        const M primitiveActiveLink = M::Identity(active, active) / step;
        const M primitiveBathLink = M::Identity(bath, bath) / step;
        const M primitiveCrossLink = M::Zero(active, bath);
        std::vector<M> staticallyRelaxed = a;
        for (auto& hessian: staticallyRelaxed)
            hessian -= c * e.ldlt().solve(c.transpose());
        const auto primitiveMatrix = reducePeriodicGaussianGLE(
            a, c, e, primitiveActiveLink, primitiveCrossLink, primitiveBathLink,
            step);
        const auto primitiveScalar =
            reducePeriodicGaussianGLE(staticallyRelaxed, c, e, step);
        check(
            (primitiveMatrix.effectiveHessian -
             primitiveScalar.effectiveHessian)
                    .norm() < 2e-11,
            "Matrix kinetic reduction recovers the primitive-link GLE formula");

        const auto direct = spectrum(full);
        const auto bathOnly = spectrum(pyy);
        const auto activeOnly = spectrum(directSchur);
        check(std::abs(direct.first - reduced.fullLogAbsDeterminant) < 2e-10,
              "Reduced bath and active determinants recover the full "
              "determinant");
        check(std::abs(bathOnly.first - reduced.bathLogAbsDeterminant) < 2e-10,
              "Reduced bath determinant matches the explicit bead bath");
        check(
            std::abs(activeOnly.first - reduced.effectiveLogAbsDeterminant) <
                2e-10,
            "Reduced active determinant matches the explicit Schur complement");
        check(direct.second == reduced.fullNegative &&
                  bathOnly.second == reduced.bathNegative &&
                  activeOnly.second == reduced.effectiveNegative,
              "Gaussian elimination preserves the full fluctuation index");
        check(reduced.effectiveNegative == 1,
              "The full action retains its single physical unstable mode");

        const auto saddleTrace = reducedGaussianGLERestrictedTrace(
            reduced, Eigen::VectorXd::Unit(beads * active, 1), beads * step);
        check(saddleTrace.dimension == beads * active - 1 &&
                  saddleTrace.codimension == 1 &&
                  saddleTrace.inertia.negative == 1 &&
                  saddleTrace.inertia.zero == 0 &&
                  saddleTrace.inertia.positive ==
                      static_cast<std::size_t>(saddleTrace.dimension - 1),
              "Restricted reduced trace has one negative direction after phase "
              "removal");
        check(saddleTrace.logAbsNormalizedDet.has_value(),
              "Resolved reduced saddle determinant is available to ImF rate "
              "evaluation");

        std::vector<M> positiveA = a;
        for (auto& block: positiveA)
            block(0, 0) += 1.;
        const auto reactant = reducePeriodicGaussianGLE(positiveA, c, e, step);
        const auto reactantTrace =
            reducedGaussianGLETrace(reactant, beads * step);
        check(reactantTrace.inertia.negative == 0 &&
                  reactantTrace.inertia.zero == 0 &&
                  reactantTrace.inertia.positive ==
                      static_cast<std::size_t>(beads * active),
              "Reduced reactant trace is positive and resolved");
        check(std::abs(reactantTrace.logPositiveTrace() +
                       .5 * reactant.effectiveLogAbsDeterminant) < 1e-12,
              "Reduced reactant trace preserves the Gaussian determinant "
              "normalization");
        const SaddleFamilyPoint familyPoint{0., 1., 1., saddleTrace};
        const double logRate =
            logImFSaddleFamilyRate(0., reactantTrace, {familyPoint}, 1.);
        check(std::isfinite(logRate),
              "Reduced GLE traces enter the existing ImF saddle-family rate");

        M zeroMode = M::Zero(active, active);
        for (Eigen::Index j = 0; j < beads; ++j) {
            M rowSum = M::Zero(active, active);
            for (Eigen::Index k = 0; k < beads; ++k) {
                M spring = M::Zero(active, active);
                if (j == k) spring.diagonal().array() = 2. / step;
                if (k == (j + 1) % beads || j == (k + 1) % beads)
                    spring.diagonal().array() -= 1. / step;
                M local = M::Zero(active, active);
                if (j == k) local = step * a[j];
                rowSum += reduced.effectiveHessian.block(j * active, k * active,
                                                         active, active) -
                          spring - local;
            }
            zeroMode += rowSum;
        }
        check(zeroMode.norm() < 1e-11,
              "The zero-frequency bath response vanishes without static double "
              "counting");

        bool rejected = false;
        M unstable = e;
        unstable(0, 0) = -1.;
        try {
            (void)reducePeriodicGaussianGLE(a, c, unstable, step);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "An unstable eliminated bath is refused");
        std::cout << checks << " reduced Gaussian GLE checks\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
