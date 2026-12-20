// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "gpr/linalg/SafeMath.h"
#include "gpr/quantum/GaussianTwistedRestriction.h"
#include "gpr/quantum/GaussianTwistedTrace.h"

namespace gpr::quantum {
struct ReducedGaussianGLEResult {
    Eigen::MatrixXd effectiveHessian;
    double bathLogAbsDeterminant{};
    double effectiveLogAbsDeterminant{};
    double fullLogAbsDeterminant{};
    Eigen::Index bathNegative{};
    Eigen::Index effectiveNegative{};
    Eigen::Index fullNegative{};
    Eigen::Index bathUnresolved{};
    Eigen::Index effectiveUnresolved{};
    Eigen::Index fullUnresolved{};
};

// Exact finite-path Schur elimination for Gaussian links with nonuniform
// durations and endpoint curvatures. The retained basis is shared at every
// bead; the eliminated bath block may vary along the path.
struct ReducedGaussianSegmentResult {
    Eigen::MatrixXd effectiveHessian;
    Eigen::MatrixXd activeBasis;
    double bathLogAbsDeterminant{};
    double effectiveLogAbsDeterminant{};
    double linkNormalizationLogDeterminant{};
    Eigen::Index bathDimension{};
    Eigen::Index activeDimension{};
    Eigen::Index fullDimension{};
    Eigen::Index effectiveNegative{};
    Eigen::Index effectiveUnresolved{};
    Eigen::Index beads{};
    Eigen::Index physicalDimension{};
    double duration{};
};

inline ReducedGaussianSegmentResult reduceGaussianSegmentsGLE(
    const std::vector<gaussian::Segment>& segments,
    const Eigen::MatrixXd& activeBasis, double unresolvedTolerance = 1e-12)
{
    using Matrix = Eigen::MatrixXd;
    using Index = Eigen::Index;
    const Index beads = static_cast<Index>(segments.size());
    const Index physical = activeBasis.rows(), active = activeBasis.cols();
    if (beads < 3 || physical <= 1 || active <= 0 || active >= physical ||
        !activeBasis.allFinite() ||
        (activeBasis.transpose() * activeBasis -
         Matrix::Identity(active, active))
                .norm() > 1e-10 ||
        !(unresolvedTolerance >= 0.) || !std::isfinite(unresolvedTolerance))
        throw std::invalid_argument(
            "Finite links and an orthonormal proper active subspace are "
            "required");
    const Index bath = physical - active, activeTotal = beads * active,
                bathTotal = beads * bath;
    if (beads > std::numeric_limits<Index>::max() / physical ||
        beads * physical > 16384 || bathTotal > 8192)
        throw std::length_error(
            "Finite Gaussian segment reduction exceeds its dense factorization "
            "limit");
    Eigen::HouseholderQR<Matrix> qr(activeBasis);
    const Matrix orthogonal =
        qr.householderQ() * Matrix::Identity(physical, physical);
    const Matrix bathBasis = orthogonal.rightCols(bath);
    Matrix aa = Matrix::Zero(activeTotal, activeTotal);
    Matrix ab = Matrix::Zero(activeTotal, bathTotal);
    Matrix bb = Matrix::Zero(bathTotal, bathTotal);
    double duration = 0., linkNormalization = 0.;
    for (Index i = 0; i < beads; ++i) {
        const auto& link = segments[static_cast<std::size_t>(i)];
        const Index j = (i + 1) % beads;
        const auto& right = link.rightEndpoint();
        if (link.A.rows() != physical || link.A.cols() != physical ||
            right.rows() != physical || right.cols() != physical ||
            link.L.rows() != physical || link.L.cols() != physical ||
            !link.A.allFinite() || !right.allFinite() || !link.L.allFinite() ||
            !std::isfinite(link.logDetL) || !(link.duration > 0.) ||
            !std::isfinite(link.duration))
            throw std::invalid_argument(
                "Gaussian links must match the active-space physical "
                "dimension");
        const Matrix aaLeft = activeBasis.transpose() * link.A * activeBasis;
        const Matrix aaRight = activeBasis.transpose() * right * activeBasis;
        const Matrix aaCross = activeBasis.transpose() * link.L * activeBasis;
        const Matrix abLeft = activeBasis.transpose() * link.A * bathBasis;
        const Matrix abRight = activeBasis.transpose() * right * bathBasis;
        const Matrix abCross = activeBasis.transpose() * link.L * bathBasis;
        const Matrix baCross =
            activeBasis.transpose() * link.L.transpose() * bathBasis;
        const Matrix bbLeft = bathBasis.transpose() * link.A * bathBasis;
        const Matrix bbRight = bathBasis.transpose() * right * bathBasis;
        const Matrix bbCross = bathBasis.transpose() * link.L * bathBasis;
        aa.block(i * active, i * active, active, active) += aaLeft;
        aa.block(j * active, j * active, active, active) += aaRight;
        aa.block(i * active, j * active, active, active) -= aaCross;
        aa.block(j * active, i * active, active, active) -= aaCross.transpose();
        ab.block(i * active, i * bath, active, bath) += abLeft;
        ab.block(j * active, j * bath, active, bath) += abRight;
        ab.block(i * active, j * bath, active, bath) -= abCross;
        ab.block(j * active, i * bath, active, bath) -= baCross;
        bb.block(i * bath, i * bath, bath, bath) += bbLeft;
        bb.block(j * bath, j * bath, bath, bath) += bbRight;
        bb.block(i * bath, j * bath, bath, bath) -= bbCross;
        bb.block(j * bath, i * bath, bath, bath) -= bbCross.transpose();
        duration += link.duration;
        linkNormalization += link.logDetL;
    }
    const double symmetryTolerance = 128 *
                                     std::numeric_limits<double>::epsilon() *
                                     std::max({1., aa.norm(), bb.norm()});
    if (!aa.allFinite() || !ab.allFinite() || !bb.allFinite() ||
        (aa - aa.transpose()).norm() > symmetryTolerance ||
        (bb - bb.transpose()).norm() > symmetryTolerance ||
        !std::isfinite(duration) || !std::isfinite(linkNormalization))
        throw std::runtime_error(
            "Assembled Gaussian segment blocks are not finite and symmetric");
    aa = (.5 * aa + .5 * aa.transpose()).eval();
    bb = (.5 * bb + .5 * bb.transpose()).eval();
    Eigen::LLT<Matrix> bathFactor(bb);
    if (bathFactor.info() != Eigen::Success)
        throw std::domain_error(
            "The finite-path eliminated Gaussian bath is not positive "
            "definite");
    const Matrix diagonal = bathFactor.matrixL().toDenseMatrix().diagonal();
    const double scale = bb.cwiseAbs().maxCoeff();
    if ((diagonal.array() <= std::sqrt(unresolvedTolerance * scale)).any())
        throw std::domain_error(
            "The finite-path eliminated Gaussian bath is unresolved");
    const double bathLog = 2. * diagonal.array().log().sum();
    const Matrix response = bathFactor.solve(ab.transpose());
    if (bathFactor.info() != Eigen::Success || !response.allFinite())
        throw std::runtime_error("Finite-path bath response solve failed");
    Matrix effective = aa - ab * response;
    if (!effective.allFinite() ||
        (effective - effective.transpose()).norm() > symmetryTolerance)
        throw std::runtime_error(
            "Finite-path reduced Gaussian exceeds symmetry tolerance");
    effective = (.5 * effective + .5 * effective.transpose()).eval();
    Eigen::SelfAdjointEigenSolver<Matrix> eigen(effective,
                                                Eigen::EigenvaluesOnly);
    if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite())
        throw std::runtime_error(
            "Finite-path reduced Gaussian eigensolve failed");
    const double effectiveScale = eigen.eigenvalues().cwiseAbs().maxCoeff();
    double effectiveLog = 0.;
    Index negative = 0, unresolved = 0;
    for (double value: eigen.eigenvalues()) {
        if (std::abs(value) <= unresolvedTolerance * effectiveScale)
            ++unresolved;
        else {
            negative += value < 0.;
            effectiveLog += std::log(std::abs(value));
        }
    }
    return {std::move(effective),
            activeBasis,
            bathLog,
            effectiveLog,
            linkNormalization,
            bathTotal,
            active,
            beads * physical,
            negative,
            unresolved,
            beads,
            physical,
            duration};
}

inline gaussian::TwistedTraceResult reducedGaussianSegmentGLETrace(
    const ReducedGaussianSegmentResult& reduced)
{
    if (reduced.fullDimension <= 0 || reduced.bathDimension <= 0 ||
        reduced.activeDimension <= 0 || reduced.effectiveHessian.rows() <= 0 ||
        reduced.effectiveHessian.rows() != reduced.effectiveHessian.cols() ||
        !(reduced.duration > 0.) || !std::isfinite(reduced.duration))
        throw std::invalid_argument(
            "A finite reduced Gaussian segment result is required");
    gaussian::TwistedTraceResult trace;
    trace.logAbsNormalizedDet = std::numeric_limits<double>::quiet_NaN();
    trace.dimension = reduced.fullDimension;
    trace.duration = reduced.duration;
    trace.inertia.positive = static_cast<std::size_t>(
        reduced.bathDimension + reduced.effectiveHessian.rows() -
        reduced.effectiveNegative - reduced.effectiveUnresolved);
    trace.inertia.negative =
        static_cast<std::size_t>(reduced.effectiveNegative);
    trace.inertia.zero = static_cast<std::size_t>(reduced.effectiveUnresolved);
    if (!trace.inertia.zero)
        trace.logAbsNormalizedDet = reduced.bathLogAbsDeterminant +
                                    reduced.effectiveLogAbsDeterminant -
                                    reduced.linkNormalizationLogDeterminant;
    return trace;
}

inline gaussian::TwistedRestrictedResult
reducedGaussianSegmentGLERestrictedTrace(
    const ReducedGaussianSegmentResult& reduced,
    const Eigen::VectorXd& phaseNormal, double unresolvedTolerance = 1e-12)
{
    using Index = Eigen::Index;
    const Index full = reduced.fullDimension;
    const Index activeTotal = reduced.effectiveHessian.rows();
    if (full <= 1 || activeTotal <= 1 || reduced.activeDimension <= 0 ||
        reduced.beads < 3 ||
        reduced.physicalDimension <= reduced.activeDimension ||
        reduced.activeBasis.rows() != reduced.physicalDimension ||
        reduced.activeBasis.cols() != reduced.activeDimension ||
        phaseNormal.size() != full || !phaseNormal.allFinite() ||
        std::abs(phaseNormal.squaredNorm() - 1.) > 1e-12 ||
        !(reduced.duration > 0.) || !(unresolvedTolerance >= 0.) ||
        !std::isfinite(unresolvedTolerance))
        throw std::invalid_argument(
            "A unit full-path phase normal and finite reduced result are "
            "required");
    if (reduced.beads * reduced.activeDimension != activeTotal ||
        reduced.beads * reduced.physicalDimension != full ||
        reduced.bathDimension != reduced.beads * (reduced.physicalDimension -
                                                  reduced.activeDimension))
        throw std::invalid_argument(
            "Reduced active and full-path dimensions differ");
    Eigen::VectorXd activeNormal(activeTotal);
    double discardedNorm = 0.;
    for (Index bead = 0; bead < reduced.beads; ++bead) {
        const auto fullBlock = phaseNormal.segment(
            bead * reduced.physicalDimension, reduced.physicalDimension);
        activeNormal.segment(bead * reduced.activeDimension,
                             reduced.activeDimension) =
            reduced.activeBasis.transpose() * fullBlock;
        discardedNorm += (fullBlock - reduced.activeBasis *
                                          activeNormal.segment(
                                              bead * reduced.activeDimension,
                                              reduced.activeDimension))
                             .squaredNorm();
    }
    if (discardedNorm > 1e-20 ||
        std::abs(activeNormal.squaredNorm() - 1.) > 1e-12)
        throw std::invalid_argument(
            "The phase normal must lie in the retained active subspace");
    Eigen::HouseholderQR<Eigen::MatrixXd> qr(activeNormal);
    const Eigen::MatrixXd q =
        qr.householderQ() * Eigen::MatrixXd::Identity(activeTotal, activeTotal);
    const Eigen::MatrixXd tangent = q.rightCols(activeTotal - 1);
    const Eigen::MatrixXd restricted =
        tangent.transpose() * reduced.effectiveHessian * tangent;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(
        restricted, Eigen::EigenvaluesOnly);
    if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite())
        throw std::runtime_error(
            "Finite-path restricted Gaussian eigensolve failed");
    gaussian::TwistedRestrictedResult trace;
    trace.logAbsNormalizedDet = std::numeric_limits<double>::quiet_NaN();
    trace.dimension = activeTotal - 1 + reduced.bathDimension;
    trace.codimension = 1;
    trace.duration = reduced.duration;
    const double scale = eigen.eigenvalues().cwiseAbs().maxCoeff();
    double logAbs =
        reduced.bathLogAbsDeterminant - reduced.linkNormalizationLogDeterminant;
    trace.inertia.positive = static_cast<std::size_t>(reduced.bathDimension);
    for (double value: eigen.eigenvalues()) {
        if (std::abs(value) <= unresolvedTolerance * scale)
            ++trace.unresolvedBorderEigenvalues;
        else {
            if (value > 0.)
                ++trace.inertia.positive;
            else
                ++trace.inertia.negative;
            logAbs += std::log(std::abs(value));
        }
    }
    if (!trace.unresolvedBorderEigenvalues) trace.logAbsNormalizedDet = logAbs;
    return trace;
}

// Eliminates a positive harmonic environment from a periodic, mass-weighted
// finite-bead action. activeHessians[j] is the statically relaxed active
// curvature A_j in V_ad(x) + 1/2 (y-E^-1 C^T x)^T E (y-E^-1 C^T x).
// The returned active Hessian includes the exact discrete Matsubara memory
// kernel; its determinant combines with the bath determinant to equal the
// determinant of the unreduced full-coordinate action.
inline ReducedGaussianGLEResult reducePeriodicGaussianGLE(
    const std::vector<Eigen::MatrixXd>& activeHessians,
    const Eigen::MatrixXd& coupling, const Eigen::MatrixXd& bathCurvature,
    double step, double unresolvedTolerance = 1e-12)
{
    using Matrix = Eigen::MatrixXd;
    const Eigen::Index beads = static_cast<Eigen::Index>(activeHessians.size());
    const Eigen::Index active = coupling.rows(), bath = coupling.cols();
    auto symmetric = [](const Matrix& matrix) {
        return (matrix - matrix.transpose()).norm() <=
               1e-12 * std::max(1., matrix.norm());
    };
    if (beads < 3 || active <= 0 || bath <= 0 || bathCurvature.rows() != bath ||
        bathCurvature.cols() != bath || !coupling.allFinite() ||
        !bathCurvature.allFinite() || !symmetric(bathCurvature) ||
        !(step > 0.) || !std::isfinite(step) || !(unresolvedTolerance >= 0.) ||
        !std::isfinite(unresolvedTolerance))
        throw std::invalid_argument(
            "Finite periodic action, coupling and symmetric bath required");
    for (const auto& hessian: activeHessians)
        if (hessian.rows() != active || hessian.cols() != active ||
            !hessian.allFinite() || !symmetric(hessian))
            throw std::invalid_argument(
                "Matching finite symmetric active Hessians required");

    Eigen::SelfAdjointEigenSolver<Matrix> bathEigen(bathCurvature);
    if (bathEigen.info() != Eigen::Success ||
        bathEigen.eigenvalues().minCoeff() <= 0.)
        throw std::invalid_argument("The eliminated GLE bath must be positive");
    const auto& frequencies = bathEigen.eigenvalues();
    const Matrix modalCoupling = coupling * bathEigen.eigenvectors();
    std::vector<Matrix> memory;
    memory.reserve(static_cast<std::size_t>(beads));
    for (Eigen::Index mode = 0; mode < beads; ++mode) {
        const double sine = gpr::safemath::sinpi(static_cast<double>(mode) /
                                                 static_cast<double>(beads));
        const double lambda = 4. * sine * sine / (step * step);
        if (!std::isfinite(lambda))
            throw std::overflow_error(
                "Periodic Gaussian GLE kinetic weight is not finite");
        Eigen::VectorXd weights(bath);
        for (Eigen::Index k = 0; k < bath; ++k) {
            const double weight =
                lambda / (frequencies[k] * (frequencies[k] + lambda));
            if (!std::isfinite(weight))
                throw std::overflow_error(
                    "Periodic Gaussian GLE memory weight is not finite");
            weights[k] = weight;
        }
        memory.push_back(modalCoupling * weights.asDiagonal() *
                         modalCoupling.transpose());
    }

    const Eigen::Index dimension = beads * active;
    Matrix effective = Matrix::Zero(dimension, dimension);
    for (Eigen::Index i = 0; i < beads; ++i) {
        for (Eigen::Index j = 0; j < beads; ++j) {
            const Eigen::Index separation = (j - i + beads) % beads;
            Matrix kernel = Matrix::Zero(active, active);
            for (Eigen::Index mode = 0; mode < beads; ++mode)
                kernel.noalias() +=
                    gpr::safemath::cospi(
                        2. * static_cast<double>(mode * separation) /
                        static_cast<double>(beads)) *
                    memory[mode];
            kernel /= static_cast<double>(beads);
            effective.block(i * active, j * active, active, active) =
                step * kernel;
            if (i == j)
                effective.block(i * active, j * active, active, active) +=
                    step * activeHessians[i];
            if (i == j)
                effective.block(i * active, j * active, active, active)
                    .diagonal()
                    .array() += 2. / step;
            if (j == (i + 1) % beads || i == (j + 1) % beads)
                effective.block(i * active, j * active, active, active)
                    .diagonal()
                    .array() -= 1. / step;
        }
    }

    const auto inertiaAndLogAbs = [unresolvedTolerance](const Matrix& matrix) {
        Eigen::SelfAdjointEigenSolver<Matrix> eigen(matrix,
                                                    Eigen::EigenvaluesOnly);
        if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite())
            throw std::runtime_error("Periodic Gaussian GLE eigensolve failed");
        Eigen::Index negative = 0, unresolved = 0;
        double logAbs = 0.;
        const double scale = eigen.eigenvalues().cwiseAbs().maxCoeff();
        for (double value: eigen.eigenvalues()) {
            if (std::abs(value) <= unresolvedTolerance * scale) {
                ++unresolved;
            } else {
                negative += value < 0.;
                logAbs += std::log(std::abs(value));
            }
        }
        return std::tuple<double, Eigen::Index, Eigen::Index>{logAbs, negative,
                                                              unresolved};
    };

    double bathLogAbs = 0.;
    Eigen::Index bathNegative = 0, bathUnresolved = 0;
    const double curvatureScale = frequencies.maxCoeff();
    for (Eigen::Index mode = 0; mode < beads; ++mode) {
        const double sine = gpr::safemath::sinpi(static_cast<double>(mode) /
                                                 static_cast<double>(beads));
        const double lambda = 4. * sine * sine / (step * step);
        if (!std::isfinite(lambda))
            throw std::overflow_error(
                "Periodic Gaussian GLE kinetic weight is not finite");
        const double kinetic = lambda * step;
        const double blockScale =
            std::max(step * curvatureScale, std::abs(kinetic));
        for (Eigen::Index k = 0; k < bath; ++k) {
            const double value = step * (frequencies[k] + lambda);
            if (!std::isfinite(value))
                throw std::overflow_error(
                    "Periodic Gaussian GLE bath weight is not finite");
            if (!(std::abs(value) > unresolvedTolerance * blockScale))
                ++bathUnresolved;
            else {
                bathNegative += value < 0.;
                bathLogAbs += std::log(std::abs(value));
            }
        }
    }
    const auto [effectiveLogAbs, effectiveNegative, effectiveUnresolved] =
        inertiaAndLogAbs(effective);
    const Eigen::Index fullNegative = bathNegative + effectiveNegative;
    const Eigen::Index fullUnresolved = bathUnresolved + effectiveUnresolved;
    return {std::move(effective), bathLogAbs,
            effectiveLogAbs,      bathLogAbs + effectiveLogAbs,
            bathNegative,         effectiveNegative,
            fullNegative,         bathUnresolved,
            effectiveUnresolved,  fullUnresolved};
}

// Eliminates a frozen positive bath for a cyclic Gaussian action with a
// matrix-valued kinetic link. The full action blocks at Fourier mode k are
// h*H_A + ell_k*L_AA, h*C + ell_k*L_AB, and h*H_B + ell_k*L_BB, where
// ell_k=2*(1-cos(2*pi*k/N)). This preserves frequency-fitted kinetic links,
// whose active-bath coupling cannot be represented by a scalar Matsubara
// memory term.
inline ReducedGaussianGLEResult reducePeriodicGaussianGLE(
    const std::vector<Eigen::MatrixXd>& activeHessians,
    const Eigen::MatrixXd& coupling, const Eigen::MatrixXd& bathCurvature,
    const Eigen::MatrixXd& activeKineticLink,
    const Eigen::MatrixXd& activeBathKineticLink,
    const Eigen::MatrixXd& bathKineticLink, double step,
    double unresolvedTolerance = 1e-12)
{
    using Matrix = Eigen::MatrixXd;
    using Index = Eigen::Index;
    const Index beads = static_cast<Index>(activeHessians.size());
    const Index active = coupling.rows(), bath = coupling.cols();
    auto symmetric = [](const Matrix& matrix) {
        return (matrix - matrix.transpose()).norm() <=
               1e-12 * std::max(1., matrix.norm());
    };
    if (beads < 3 || active <= 0 || bath <= 0 || bathCurvature.rows() != bath ||
        bathCurvature.cols() != bath || activeKineticLink.rows() != active ||
        activeKineticLink.cols() != active ||
        activeBathKineticLink.rows() != active ||
        activeBathKineticLink.cols() != bath ||
        bathKineticLink.rows() != bath || bathKineticLink.cols() != bath ||
        !coupling.allFinite() || !bathCurvature.allFinite() ||
        !activeKineticLink.allFinite() || !activeBathKineticLink.allFinite() ||
        !bathKineticLink.allFinite() || !symmetric(bathCurvature) ||
        !symmetric(activeKineticLink) || !symmetric(bathKineticLink) ||
        !(step > 0.) || !std::isfinite(step) || !(unresolvedTolerance >= 0.) ||
        !std::isfinite(unresolvedTolerance))
        throw std::invalid_argument(
            "Finite periodic active, bath and kinetic blocks are required");
    for (const auto& hessian: activeHessians)
        if (hessian.rows() != active || hessian.cols() != active ||
            !hessian.allFinite() || !symmetric(hessian))
            throw std::invalid_argument(
                "Matching finite symmetric active curvatures are required");

    const Index dimension = beads * active;
    Matrix effective = Matrix::Zero(dimension, dimension);
    std::vector<Matrix> schurModes;
    schurModes.reserve(static_cast<std::size_t>(beads));
    double bathLogAbs = 0.;
    for (Index mode = 0; mode < beads; ++mode) {
        const double sine = gpr::safemath::sinpi(static_cast<double>(mode) /
                                                 static_cast<double>(beads));
        const double ell = 4. * sine * sine;
        const Matrix bathBlock = step * bathCurvature + ell * bathKineticLink;
        Eigen::LLT<Matrix> factor(bathBlock);
        if (factor.info() != Eigen::Success)
            throw std::domain_error(
                "Frequency-mode Gaussian GLE bath is not positive definite");
        const Matrix diagonal = factor.matrixL().toDenseMatrix();
        const double scale = bathBlock.cwiseAbs().maxCoeff();
        if ((diagonal.diagonal().array() <=
             std::sqrt(unresolvedTolerance * scale))
                .any())
            throw std::domain_error(
                "Frequency-mode Gaussian GLE bath is unresolved");
        bathLogAbs += 2. * diagonal.diagonal().array().log().sum();
        const Matrix cross = step * coupling + ell * activeBathKineticLink;
        const Matrix response = factor.solve(cross.transpose());
        if (factor.info() != Eigen::Success || !response.allFinite())
            throw std::runtime_error(
                "Frequency-mode Gaussian GLE bath solve failed");
        schurModes.push_back(cross * response);
    }

    for (Index bead = 0; bead < beads; ++bead) {
        const Index next = (bead + 1) % beads;
        effective.block(bead * active, bead * active, active, active) +=
            step * activeHessians[static_cast<std::size_t>(bead)] +
            2. * activeKineticLink;
        effective.block(bead * active, next * active, active, active) -=
            activeKineticLink;
        effective.block(next * active, bead * active, active, active) -=
            activeKineticLink.transpose();
    }
    for (Index i = 0; i < beads; ++i)
        for (Index j = 0; j < beads; ++j) {
            const Index separation = (j - i + beads) % beads;
            Matrix block = Matrix::Zero(active, active);
            for (Index mode = 0; mode < beads; ++mode)
                block.noalias() +=
                    gpr::safemath::cospi(
                        2. * static_cast<double>(mode * separation) /
                        static_cast<double>(beads)) *
                    schurModes[static_cast<std::size_t>(mode)];
            effective.block(i * active, j * active, active, active) -=
                block / static_cast<double>(beads);
        }
    const double symmetryTolerance = 128. *
                                     std::numeric_limits<double>::epsilon() *
                                     std::max(1., effective.norm());
    if (!effective.allFinite() ||
        (effective - effective.transpose()).norm() > symmetryTolerance)
        throw std::runtime_error(
            "Reduced frequency-fitted GLE precision exceeds symmetry "
            "tolerance");
    effective = (.5 * effective + .5 * effective.transpose()).eval();
    Eigen::SelfAdjointEigenSolver<Matrix> eigen(effective,
                                                Eigen::EigenvaluesOnly);
    if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite())
        throw std::runtime_error(
            "Reduced frequency-fitted GLE eigensolve failed");
    const double scale = eigen.eigenvalues().cwiseAbs().maxCoeff();
    Index negative = 0, unresolved = 0;
    double effectiveLogAbs = 0.;
    for (const double value: eigen.eigenvalues()) {
        if (std::abs(value) <= unresolvedTolerance * scale)
            ++unresolved;
        else {
            negative += value < 0.;
            effectiveLogAbs += std::log(std::abs(value));
        }
    }
    return {std::move(effective),
            bathLogAbs,
            effectiveLogAbs,
            bathLogAbs + effectiveLogAbs,
            0,
            negative,
            negative,
            0,
            unresolved,
            unresolved};
}

// Builds the active reactant trace used in a saddle-family rate ratio. The
// eliminated-bath determinant is reported by the reduction result and cancels
// only when the same E and C define the saddle and reactant integrations.
inline gaussian::TwistedTraceResult reducedGaussianGLETrace(
    const ReducedGaussianGLEResult& reduced, double duration,
    double unresolvedTolerance = 1e-12)
{
    const Eigen::Index dimension = reduced.effectiveHessian.rows();
    if (dimension <= 0 || reduced.effectiveHessian.cols() != dimension ||
        !(duration > 0.) || !std::isfinite(duration) ||
        !(unresolvedTolerance >= 0.) || !std::isfinite(unresolvedTolerance))
        throw std::invalid_argument(
            "Finite reduced Gaussian trace and duration required");
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(
        reduced.effectiveHessian, Eigen::EigenvaluesOnly);
    if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite())
        throw std::runtime_error("Reduced Gaussian trace eigensolve failed");
    gaussian::TwistedTraceResult trace;
    trace.logAbsNormalizedDet = std::numeric_limits<double>::quiet_NaN();
    trace.dimension = dimension;
    trace.duration = duration;
    const double scale = eigen.eigenvalues().cwiseAbs().maxCoeff();
    double resolvedLogAbs = 0.;
    for (double value: eigen.eigenvalues()) {
        if (!(std::abs(value) > unresolvedTolerance * scale)) {
            ++trace.unresolvedSchurEigenvalues;
            ++trace.inertia.zero;
        } else {
            if (value > 0.)
                ++trace.inertia.positive;
            else
                ++trace.inertia.negative;
            resolvedLogAbs += std::log(std::abs(value));
        }
    }
    if (!trace.unresolvedSchurEigenvalues && !trace.inertia.negative)
        trace.logAbsNormalizedDet = resolvedLogAbs;
    return trace;
}

// Restricts the reduced active ring Hessian to the supplied unit phase plane.
// The phase normal must lie entirely in the retained active coordinates so
// its coarea Jacobian is unchanged by bath integration.
inline gaussian::TwistedRestrictedResult reducedGaussianGLERestrictedTrace(
    const ReducedGaussianGLEResult& reduced, const Eigen::VectorXd& phaseNormal,
    double duration, double unresolvedTolerance = 1e-12)
{
    const Eigen::Index fullDimension = reduced.effectiveHessian.rows();
    if (fullDimension < 2 || reduced.effectiveHessian.cols() != fullDimension ||
        phaseNormal.size() != fullDimension || !phaseNormal.allFinite() ||
        std::abs(phaseNormal.squaredNorm() - 1.) > 1e-12 || !(duration > 0.) ||
        !std::isfinite(duration) || !(unresolvedTolerance >= 0.) ||
        !std::isfinite(unresolvedTolerance))
        throw std::invalid_argument(
            "Finite reduced Gaussian ring and unit phase normal required");
    Eigen::HouseholderQR<Eigen::MatrixXd> qr(phaseNormal);
    Eigen::MatrixXd orthogonal =
        qr.householderQ() *
        Eigen::MatrixXd::Identity(fullDimension, fullDimension);
    const Eigen::MatrixXd tangent = orthogonal.rightCols(fullDimension - 1);
    const Eigen::MatrixXd restricted =
        tangent.transpose() * reduced.effectiveHessian * tangent;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(
        restricted, Eigen::EigenvaluesOnly);
    if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite())
        throw std::runtime_error(
            "Reduced restricted Gaussian eigensolve failed");
    gaussian::TwistedRestrictedResult trace;
    trace.logAbsNormalizedDet = std::numeric_limits<double>::quiet_NaN();
    trace.dimension = fullDimension - 1;
    trace.codimension = 1;
    trace.duration = duration;
    double logAbs = 0.;
    const double scale = eigen.eigenvalues().cwiseAbs().maxCoeff();
    for (double value: eigen.eigenvalues()) {
        if (std::abs(value) <= unresolvedTolerance * scale) {
            ++trace.unresolvedBorderEigenvalues;
        } else {
            if (value > 0.)
                ++trace.inertia.positive;
            else
                ++trace.inertia.negative;
            logAbs += std::log(std::abs(value));
        }
    }
    if (!trace.unresolvedBorderEigenvalues) trace.logAbsNormalizedDet = logAbs;
    return trace;
}
}  // namespace gpr::quantum
