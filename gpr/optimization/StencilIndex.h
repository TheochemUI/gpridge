// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPRIDGEIZATION_STENCIL_INDEX_H_
#define GPRIDGEIZATION_STENCIL_INDEX_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "CartesianMasses.h"

namespace gpr::optim {

/// Largest singular value of `matrix`, using JacobiSVD for small matrices
/// and BDCSVD for larger ones to avoid O(n^3) Jacobi sweep overhead at
/// hundreds of degrees of freedom while preserving full-precision bounds.
inline double largestSingularValue(const Eigen::MatrixXd& matrix)
{
    if (matrix.size() == 0 || matrix.isZero(0.0)) return 0.0;
    const Eigen::Index dim = std::min(matrix.rows(), matrix.cols());
    if (dim < 32) {
        return Eigen::JacobiSVD<Eigen::MatrixXd>(matrix).singularValues()(0);
    }
    return Eigen::BDCSVD<Eigen::MatrixXd>(matrix).singularValues()(0);
}

/// Saddle index of a complete Cartesian central-difference stencil, decided
/// as the independent validation decides it: the mass-weighted Hessian on
/// the vibrational complement of rigid motion, signed against the spectral
/// norm of its antisymmetric part. Weak modes inside that resolution are
/// refined by a Richardson pair of stencils along each mode.
struct StencilIndex {
    bool valid = false;
    /// Vibrational eigenvalues, ascending, eV/(A^2 amu).
    Eigen::VectorXd curvatures;
    /// Mass-weighted eigenvectors on the 3N coordinates.
    Eigen::MatrixXd modes;
    double resolution = 0.0;
    /// Symmetrized mass-weighted Hessian on the 3N coordinates.
    Eigen::MatrixXd hessian;
};

/// Mass-weighted translations and, for an isolated molecule, rotations
/// about the centre of mass. A fixed lattice breaks rotational symmetry.
inline Eigen::MatrixXd massWeightedRigidMotions(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& masses,
    bool periodic = false)
{
    const Eigen::Index n = masses.size();
    const Eigen::Index columns = periodic ? 3 : 6;
    // No atoms: masses.sum() is 0 and the 0-by-6 basis makes JacobiSVD assert.
    // A short position vector makes segment<3> read off the end. A
    // non-positive mass makes the mass-weighted basis undefined.
    if (n <= 0 || positions.size() != 3 * n || !positions.allFinite() ||
        !masses.allFinite() || (masses.array() <= 0.0).any())
        return Eigen::MatrixXd(0, columns);
    Eigen::Vector3d centre = Eigen::Vector3d::Zero();
    if (!periodic) {
        for (Eigen::Index i = 0; i < n; ++i)
            centre += masses(i) * positions.segment<3>(3 * i);
        centre /= masses.sum();
    }
    Eigen::MatrixXd basis = Eigen::MatrixXd::Zero(3 * n, columns);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double root = std::sqrt(masses(i));
        basis.block<3, 3>(3 * i, 0).diagonal().setConstant(root);
        if (periodic) continue;
        const Eigen::Vector3d r = positions.segment<3>(3 * i) - centre;
        for (int k = 0; k < 3; ++k) {
            Eigen::Vector3d axis = Eigen::Vector3d::Zero();
            axis(k) = 1.0;
            basis.block<3, 1>(3 * i, 3 + k) = root * r.cross(axis);
        }
    }
    return basis;
}

/// Orthonormal basis of the mass-weighted coordinates orthogonal to the
/// rigid motions at `positions`: the left singular vectors of the rigid
/// basis beyond its numerical rank (three in a periodic cell, five for a
/// linear molecule and six for a nonlinear molecule).
inline Eigen::MatrixXd vibrationalComplement(const Eigen::VectorXd& positions,
                                             const Eigen::VectorXd& masses,
                                             bool periodic = false)
{
    const Eigen::MatrixXd rigid =
        massWeightedRigidMotions(positions, masses, periodic);
    // A non-finite basis (NaN positions, a non-positive mass) makes Jacobi
    // report rank 0 and a full U. rightCols then spans every coordinate, and
    // the eigen-solve reports a zero spectrum. An empty basis asserts.
    if (positions.size() == 0 || rigid.rows() != positions.size() ||
        !rigid.allFinite())
        return Eigen::MatrixXd(0, 0);
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(rigid, Eigen::ComputeFullU);
    if (svd.info() != Eigen::Success ||
        svd.matrixU().cols() != positions.size() ||
        svd.rank() > positions.size())
        return Eigen::MatrixXd(0, 0);
    return svd.matrixU().rightCols(positions.size() - svd.rank());
}
/// `columns` holds the Cartesian Hessian actions: column j is the central
/// difference of the gradient along Cartesian coordinate j.
/// `measured`, when it has fewer orthonormal Cartesian columns than there are
/// coordinates, names the directions the stencil displaced along; the other
/// columns of `columns` were rebuilt, not measured. The resolution is then
/// the antisymmetric norm of the mass-weighted block on the image sqrt(M)
/// `measured`, which reads only the measured columns. The spectrum is the
/// physical complement's when the image contains it. A periodic cell
/// requires all 3N-3 modes, including rotations. An incomplete periodic
/// stencil cannot establish the index.
/// `anchored` says that frozen atoms hold the geometry: moving the other
/// atoms rigidly is then no symmetry, and the spectrum is that of the
/// image, or of every coordinate, with no rigid motion removed.
inline StencilIndex analyzeStencilIndex(
    const Eigen::MatrixXd& columns, const Eigen::VectorXd& positions,
    const Eigen::VectorXd& masses, const Eigen::MatrixXd* measured = nullptr,
    bool anchored = false, bool periodic = false)
{
    StencilIndex out;
    const Eigen::Index dof = positions.size();
    // dof == 0 reaches a 0-by-0 product, which asserts. Non-finite
    // positions or a non-positive mass make the rigid complement undefined.
    // Rejecting them here also stops the reduced branch from substituting
    // the measured image and certifying that geometry.
    if (dof == 0 || columns.rows() != dof || columns.cols() != dof ||
        masses.size() * 3 != dof || !columns.allFinite() ||
        !positions.allFinite() || !masses.allFinite() ||
        (masses.array() <= 0.0).any())
        return out;
    if (measured && (measured->rows() != dof || measured->cols() == 0 ||
                     !measured->allFinite()))
        return out;

    const bool full =
        !measured || (measured->cols() == dof && measured->isIdentity(0.0));
    const Eigen::VectorXd root = cartesianMassRoots(masses);
    const Eigen::VectorXd inverse_root = root.cwiseInverse();
    // Form each pair once. The same weight and midpoint reach both triangles.
    // A finite pair near the top of the exponent range can overflow a sum.
    Eigen::MatrixXd antisymmetric(dof, dof);
    out.hessian.resize(dof, dof);
    for (Eigen::Index j = 0; j < dof; ++j) {
        const double right = inverse_root(j);
        out.hessian(j, j) = columns(j, j) * (right * right);
        antisymmetric(j, j) = 0.0;
        for (Eigen::Index i = j + 1; i < dof; ++i) {
            const double a = columns(i, j);
            const double b = columns(j, i);
            const double weight = inverse_root(i) * right;
            const double sym = std::midpoint(a, b) * weight;
            const double skew = std::midpoint(a, -b) * weight;
            out.hessian(i, j) = out.hessian(j, i) = sym;
            antisymmetric(i, j) = skew;
            antisymmetric(j, i) = -skew;
        }
    }
    if (!out.hessian.allFinite() || !antisymmetric.allFinite()) return out;

    Eigen::MatrixXd vibrational;
    if (!full) {
        const Eigen::MatrixXd weighted = root.asDiagonal() * (*measured);
        if (!weighted.allFinite()) return out;
        // Even a square stencil can repeat a direction. Keep only the
        // numerical column space, with the same floor as the Ritz probes.
        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(weighted);
        qr.setThreshold(1e-8);
        const Eigen::Index rank = qr.rank();
        if (rank <= 0) return out;
        if (rank < dof) {
            Eigen::MatrixXd image =
                qr.householderQ() * Eigen::MatrixXd::Identity(dof, rank);
            if (!image.allFinite()) return out;
            const Eigen::MatrixXd block =
                image.transpose() * antisymmetric * image;
            if (!block.allFinite()) return out;
            out.resolution = largestSingularValue(block);
            if (anchored) {
                vibrational = std::move(image);
            } else {
                vibrational =
                    vibrationalComplement(positions, masses, periodic);
                if (vibrational.rows() != dof) return out;
                const double outside =
                    (vibrational - image * (image.transpose() * vibrational))
                        .norm();
                if (vibrational.cols() == 0 || !(outside <= 1e-8)) {
                    if (periodic) return out;
                    vibrational = std::move(image);
                }
            }
        }
    }
    if (vibrational.size() == 0) {
        out.resolution = largestSingularValue(antisymmetric);
        if (!anchored)
            vibrational = vibrationalComplement(positions, masses, periodic);
    }
    if (!std::isfinite(out.resolution)) return out;

    // A complete anchored stencil is already in the eigenproblem's basis.
    // Avoid constructing an identity and multiplying by it three times.
    const bool direct = anchored && vibrational.size() == 0;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum;
    if (direct) {
        spectrum.compute(out.hessian);
    } else {
        if (vibrational.rows() != dof || vibrational.cols() == 0) return out;
        Eigen::MatrixXd projected =
            vibrational.transpose() * out.hessian * vibrational;
        if (!projected.allFinite()) return out;
        // SelfAdjointEigenSolver reads the lower triangle.
        for (Eigen::Index j = 0; j < projected.cols(); ++j)
            for (Eigen::Index i = j + 1; i < projected.rows(); ++i)
                projected(i, j) =
                    std::midpoint(projected(i, j), projected(j, i));
        spectrum.compute(projected);
    }
    if (spectrum.info() != Eigen::Success ||
        !spectrum.eigenvalues().allFinite() ||
        !spectrum.eigenvectors().allFinite())
        return out;
    out.curvatures = spectrum.eigenvalues();
    if (direct)
        out.modes = spectrum.eigenvectors();
    else
        out.modes.noalias() = vibrational * spectrum.eigenvectors();
    const double scale = out.curvatures.cwiseAbs().maxCoeff();
    out.resolution =
        std::max(out.resolution, std::numeric_limits<double>::epsilon() *
                                     static_cast<double>(std::max<Eigen::Index>(
                                         1, out.curvatures.size())) *
                                     scale);
    out.valid = out.modes.allFinite() && std::isfinite(out.resolution);
    return out;
}

/// A weak mode refined by four gradients along it: both signs of the
/// stencil step and of half the step. The Richardson action is exact
/// through the quartic force term, and the difference of the two stencils
/// is its truncation estimate.
struct RefinedWeakModes {
    bool valid = false;
    /// Refined curvatures of the weak block, ascending, eV/(A^2 amu).
    Eigen::VectorXd curvatures;
    /// Their mass-weighted directions on the 3N coordinates.
    Eigen::MatrixXd modes;
    /// Entrywise error envelope of the refined block, as a spectral bound.
    double error = 0.0;
    /// Measured actions and signed truncation estimates in the input basis.
    Eigen::MatrixXd action;
    Eigen::MatrixXd truncation;
    /// Cartesian unit directions of the input modes, one column each, and
    /// the mean gradient of the coarse pair along each, (g(+h) + g(-h)) / 2
    /// as a column: with the centre gradient it gives the second difference
    /// of the gradient along the mode, the rate at which the mode's own
    /// curvature changes along it.
    Eigen::MatrixXd directions;
    /// Inverse effective mass of each Cartesian unit direction, 1/(d^T M d).
    Eigen::VectorXd inverse_mass;
    Eigen::MatrixXd even;
    double step = 0.0;
    /// Bound on the oracle noise in each refined curvature entry,
    /// eV/(A^2 amu), added to every error the block reports. Zero unless
    /// the caller passes a noise multiplier.
    double noise_floor = 0.0;
};

/// `weak` holds mass-weighted mode columns. `gradients` takes Cartesian
/// positions as columns and returns their gradients as rows, so the host
/// can evaluate the whole batch at once.
///
/// The difference of the two stencils estimates truncation only when the
/// oracle is exact. With gradient noise of standard deviation s in each
/// coarse curvature, the half step doubles it, the difference has
/// standard deviation sqrt(5) s and the Richardson value sqrt(65)/3 s,
/// so one third of the absolute coarse-minus-fine difference understates
/// the error of the Richardson value by a factor of about 3.6. A positive
/// `noise_multiplier` m adds m times the root mean square of the
/// coarse-minus-fine curvatures, pooled over the refined modes, to every entry
/// of the error envelope. m = 3.6 is three standard deviations of the
/// Richardson value when the differences are noise.
template <typename Gradients>
RefinedWeakModes refineWeakModes(const Eigen::VectorXd& positions,
                                 const Eigen::VectorXd& masses,
                                 const Eigen::MatrixXd& weak, double step,
                                 const Gradients& gradients,
                                 double noise_multiplier = 0.0)
{
    RefinedWeakModes out;
    const Eigen::Index dof = positions.size();
    const Eigen::Index k = weak.cols();
    if (k == 0 || weak.rows() != dof || masses.size() * 3 < dof ||
        !positions.allFinite() || !weak.allFinite() || !(step > 0.0) ||
        !std::isfinite(step))
        return out;
    const double half_step = 0.5 * step;
    if (!(half_step > 0.0) || !std::isfinite(half_step) ||
        !std::isfinite(2.0 * step))
        return out;
    Eigen::VectorXd root(dof);
    for (Eigen::Index i = 0; i < dof; ++i) {
        const double mass = masses(i / 3);
        if (!(mass > 0.0) || !std::isfinite(mass)) return out;
        root(i) = std::sqrt(mass);
    }
    Eigen::MatrixXd directions(dof, k);
    Eigen::VectorXd norms(k);
    for (Eigen::Index j = 0; j < k; ++j) {
        const Eigen::VectorXd cartesian = weak.col(j).cwiseQuotient(root);
        norms(j) = cartesian.norm();
        if (!(norms(j) > 0.0)) return out;
        directions.col(j) = cartesian / norms(j);
    }
    Eigen::MatrixXd points(dof, 4 * k);
    const double offsets[4] = {step, -step, half_step, -half_step};
    bool stationary = false;
    for (Eigen::Index j = 0; j < k; ++j) {
        const Eigen::VectorXd coarse = step * directions.col(j);
        const Eigen::VectorXd fine = half_step * directions.col(j);
        const Eigen::VectorXd plus = positions + coarse;
        const Eigen::VectorXd plus_fine = positions + fine;
        const Eigen::VectorXd minus = positions - coarse;
        const Eigen::VectorXd minus_fine = positions - fine;
        // A step below the coordinate ulp leaves every sample on the
        // centre. The difference quotient is then a false zero curvature
        // and the eigen-solve still reports success. The samples are still
        // measured: coincident requests are one gradient evaluation, and
        // the certificate stays unresolved.
        if (!coarse.allFinite() || !fine.allFinite() || !plus.allFinite() ||
            !plus_fine.allFinite() || !minus.allFinite() ||
            !minus_fine.allFinite())
            return out;
        if ((plus - positions).squaredNorm() == 0.0 ||
            (plus_fine - positions).squaredNorm() == 0.0)
            stationary = true;
        for (int o = 0; o < 4; ++o)
            points.col(4 * j + o) = positions + offsets[o] * directions.col(j);
    }
    const Eigen::MatrixXd g = gradients(points);
    if (g.rows() != 4 * k || g.cols() != dof || !g.allFinite()) return out;
    if (stationary) return out;
    Eigen::MatrixXd action(dof, k), truncation(dof, k), even(dof, k);
    for (Eigen::Index j = 0; j < k; ++j) {
        const Eigen::VectorXd coarse =
            (g.row(4 * j) - g.row(4 * j + 1)).transpose() / (2.0 * step);
        const Eigen::VectorXd fine =
            (g.row(4 * j + 2) - g.row(4 * j + 3)).transpose() / step;
        // Mass-weighted action of the unit mass-weighted mode.
        action.col(j) =
            ((4.0 * fine - coarse) / 3.0).cwiseQuotient(root) * norms(j);
        truncation.col(j) =
            ((coarse - fine) / 3.0).cwiseQuotient(root) * norms(j);
        even.col(j) = 0.5 * (g.row(4 * j) + g.row(4 * j + 1)).transpose();
    }
    const Eigen::MatrixXd projected = weak.transpose() * action;
    const Eigen::MatrixXd symmetric = 0.5 * (projected + projected.transpose());
    const Eigen::MatrixXd projected_error = weak.transpose() * truncation;
    if (noise_multiplier > 0.0 && std::isfinite(noise_multiplier)) {
        // projected_error holds (coarse - fine) / 3 on the refined modes.
        const double spread =
            3.0 * std::sqrt(projected_error.diagonal().squaredNorm() /
                            static_cast<double>(k));
        out.noise_floor = noise_multiplier * spread;
    }
    Eigen::MatrixXd envelope =
        0.5 * (projected_error.cwiseAbs() +
               projected_error.transpose().cwiseAbs()) +
        (0.5 * (projected - projected.transpose())).cwiseAbs();
    envelope.array() += out.noise_floor;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(symmetric);
    if (spectrum.info() != Eigen::Success) return out;
    out.curvatures = spectrum.eigenvalues();
    out.modes = weak * spectrum.eigenvectors();
    out.error = largestSingularValue(envelope);
    out.action = action;
    out.truncation = truncation;
    out.directions = directions;
    out.inverse_mass = norms.array().square();
    out.even = even;
    out.step = step;
    out.valid = true;
    return out;
}

/// A second negative curvature in the soft-mode block, past the
/// truncation error of the same four-point difference the full stencil
/// uses. Eight samples instead of a fresh 3N stencil.
struct SoftModeRefusal {
    bool higher_order = false;
    double second = std::numeric_limits<double>::quiet_NaN();
    double error = std::numeric_limits<double>::quiet_NaN();
};

template <typename Gradients>
SoftModeRefusal refuseSecondNegativeMode(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& masses,
    const Eigen::MatrixXd& mass_weighted_modes, double step,
    const Gradients& gradients, double noise_multiplier = 0.0)
{
    SoftModeRefusal out;
    if (mass_weighted_modes.cols() < 2 || !(step > 0.0)) return out;
    const Eigen::MatrixXd modes = mass_weighted_modes.leftCols(2);
    const auto refined = refineWeakModes(positions, masses, modes, step,
                                         gradients, noise_multiplier);
    if (!refined.valid || refined.curvatures.size() < 2) return out;
    out.second = refined.curvatures(1);
    out.error = refined.error;
    out.higher_order = std::isfinite(refined.curvatures(1)) &&
                       std::isfinite(refined.error) &&
                       refined.curvatures(1) < -std::max(refined.error, 0.0);
    return out;
}

/// Complete physical index, conditional on the measured error envelopes.
/// An unresolved restriction certifies neither a saddle nor a minimum.
struct StencilIndexCertificate {
    bool first_order = false;
    bool higher_order = false;
    double negative_upper = std::numeric_limits<double>::infinity();
    double positive_lower = -std::numeric_limits<double>::infinity();
    double negative_pair_upper = std::numeric_limits<double>::infinity();
    Eigen::Index refined_positive_modes = 0;
    double weak_lower = -std::numeric_limits<double>::infinity();
    double weak_error = std::numeric_limits<double>::infinity();
    double weak_block_lower = -std::numeric_limits<double>::infinity();
    double weak_block_error = std::numeric_limits<double>::infinity();
    Eigen::MatrixXd hessian;
    Eigen::VectorXd escape;
    /// The higher-order verdict came from the refined weak block: the
    /// second negative mode is a weak mode whose refined curvature is
    /// negative beyond its error, not a mode the coarse stencil resolves.
    bool weak_higher_order = false;
    /// The softest weak mode of the stencil as a Cartesian unit direction,
    /// the mean gradient of its coarse refinement pair and the step of
    /// that pair; empty until a weak mode is refined. With the centre
    /// gradient they give the rate at which the mode's curvature changes
    /// along the mode (see weakModeContinuation).
    Eigen::VectorXd weak_direction;
    Eigen::VectorXd weak_even;
    double weak_step = 0.0;
    /// Converts the Cartesian curvature rate to eV/(A^3 amu).
    double weak_inverse_mass = 1.0;
    /// Probes this certificate measured along unresolved modes. Columns of
    /// ~refinement_points~ are Cartesian positions; rows of
    /// ~refinement_gradients~ are the matching raw gradients. Empty when the
    /// coarse stencil already decided the index.
    Eigen::MatrixXd refinement_points;
    Eigen::MatrixXd refinement_gradients;
};

/// A second comparison bound in the eigenbasis of the weak block. For
/// abs(D) <= E, and abs(U^T D U) <= abs(U)^T E abs(U); the complete tail
/// coupling is bounded by C abs(U). The Gram defect accounts for a computed
/// rotation that is not exactly orthogonal. All bounds remain conditional on E.
inline double rotatedPositiveRestrictionLowerBound(
    const Eigen::MatrixXd& block, const Eigen::MatrixXd& errors,
    const Eigen::MatrixXd& coupling, const Eigen::VectorXd& tail,
    double allowance)
{
    const double unresolved = -std::numeric_limits<double>::infinity();
    const Eigen::Index weak = block.rows();
    const Eigen::Index dimension = weak + tail.size();
    if (weak < 2) return unresolved;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(block);
    if (spectrum.info() != Eigen::Success) return unresolved;
    const Eigen::MatrixXd rotation = spectrum.eigenvectors();
    const Eigen::MatrixXd magnitude = rotation.cwiseAbs();
    const Eigen::MatrixXd transformed = rotation.transpose() * block * rotation;
    const Eigen::MatrixXd symmetric =
        0.5 * (transformed + transformed.transpose());
    const Eigen::MatrixXd envelope = magnitude.transpose() * errors * magnitude;
    const Eigen::MatrixXd cross = coupling * magnitude;
    Eigen::MatrixXd comparison = Eigen::MatrixXd::Zero(dimension, dimension);
    comparison.topLeftCorner(weak, weak) = -symmetric.cwiseAbs() - envelope;
    comparison.diagonal().head(weak) =
        symmetric.diagonal() - envelope.diagonal();
    comparison.bottomLeftCorner(tail.size(), weak) = -cross;
    comparison.topRightCorner(weak, tail.size()) = -cross.transpose();
    comparison.diagonal().tail(tail.size()) = tail;
    const double roundoff =
        64.0 * std::numeric_limits<double>::epsilon() * dimension;
    const double gram_defect = (rotation.transpose() * rotation -
                                Eigen::MatrixXd::Identity(weak, weak))
                                   .norm() +
                               roundoff * magnitude.squaredNorm();
    if (!(gram_defect < 1.0) || !comparison.allFinite()) return unresolved;
    const double scale =
        (magnitude.transpose() * (block.cwiseAbs() + errors) * magnitude)
            .norm() +
        cross.norm() + comparison.norm();
    // Congruence also transports the original roundoff perturbation.
    const double rotated_allowance =
        (1.0 + gram_defect) * allowance + roundoff * scale;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> lower(
        comparison, Eigen::EigenvaluesOnly);
    if (lower.info() != Eigen::Success) return unresolved;
    const double bound = lower.eigenvalues()(0) - rotated_allowance;
    return bound / (bound >= 0.0 ? 1.0 + gram_defect : 1.0 - gram_defect);
}

/// Refine unresolved modes in one batch and retain the complete positive
/// restriction, including its coupling to the resolved complement. The
/// same comparison matrix determines the independent validation's bound.
template <typename Gradients>
StencilIndexCertificate certifyStencilIndex(
    const StencilIndex& index, const Eigen::VectorXd& positions,
    const Eigen::VectorXd& masses, double step, const Gradients& gradients,
    Eigen::Index minimum_weak = 0, double noise_multiplier = 0.0)
{
    StencilIndexCertificate out;
    const Eigen::Index dimension = index.curvatures.size();
    if (!index.valid || dimension == 0) return out;
    out.hessian = index.hessian;
    out.negative_upper = index.curvatures(0) + index.resolution;
    if (dimension > 1 && index.curvatures(1) < -index.resolution) {
        out.higher_order = true;
        out.negative_pair_upper = index.curvatures(1) + index.resolution;
        out.escape = index.modes.col(1);
        return out;
    }
    const bool refine_lowest =
        std::abs(index.curvatures(0)) <= index.resolution;
    Eigen::Index weak = 0;
    while (weak + 1 < dimension &&
           index.curvatures(weak + 1) <= index.resolution)
        ++weak;
    weak = std::max(weak, std::min(minimum_weak, dimension - 1));
    out.refined_positive_modes = weak;
    if (weak == 0) {
        out.positive_lower = dimension > 1
                                 ? index.curvatures(1) - index.resolution
                                 : std::numeric_limits<double>::infinity();
        if (!refine_lowest) {
            out.first_order = out.negative_upper < 0.0;
            return out;
        }
    }
    if (index.curvatures(0) > index.resolution) return out;

    const Eigen::Index begin = refine_lowest ? 0 : 1;
    const Eigen::Index count = weak + (refine_lowest ? 1 : 0);
    const Eigen::MatrixXd basis = index.modes.middleCols(begin, count);
    const auto refined = refineWeakModes(positions, masses, basis, step,
                                         gradients, noise_multiplier);
    if (!refined.valid) return out;
    // The pooled refinement spread rests on one difference per refined
    // mode and can come out small by chance when few modes are refined.
    // The antisymmetric part of the full stencil pools every entry: its
    // spectral norm is about sqrt(n) times the noise s of one coarse
    // curvature. A coarse-minus-fine difference has standard deviation
    // sqrt(5) s, so the same multiplier on sqrt(5) s is the floor's lower
    // limit.
    double noise = refined.noise_floor;
    if (noise_multiplier > 0.0 && std::isfinite(noise_multiplier))
        noise = std::max(noise, noise_multiplier * std::sqrt(5.0) *
                                    index.resolution /
                                    std::sqrt(static_cast<double>(dimension)));

    const Eigen::MatrixXd projected = index.modes.transpose() * refined.action;
    Eigen::MatrixXd nominal = index.curvatures.asDiagonal();
    nominal.middleCols(begin, count) = projected;
    nominal.middleRows(begin, count) = projected.transpose();
    const Eigen::MatrixXd refined_block = projected.middleRows(begin, count);
    nominal.block(begin, begin, count, count) =
        0.5 * (refined_block + refined_block.transpose());
    Eigen::MatrixXd correction = nominal;
    correction.diagonal() -= index.curvatures;
    out.hessian += index.modes * correction * index.modes.transpose();

    if (weak > 0) {
        out.weak_direction = refined.directions.col(1 - begin);
        out.weak_even = refined.even.col(1 - begin);
        out.weak_step = refined.step;
        out.weak_inverse_mass = refined.inverse_mass(1 - begin);
    }
    const auto positive_modes = index.modes.middleCols(1, weak);
    const auto action = refined.action.rightCols(weak);
    const auto truncation = refined.truncation.rightCols(weak);
    const Eigen::MatrixXd block = positive_modes.transpose() * action;
    const Eigen::MatrixXd symmetric = 0.5 * (block + block.transpose());
    const Eigen::MatrixXd block_error = positive_modes.transpose() * truncation;
    Eigen::MatrixXd errors =
        0.5 * (block_error.cwiseAbs() + block_error.transpose().cwiseAbs()) +
        (0.5 * (block - block.transpose())).cwiseAbs();
    errors.array() += noise;
    Eigen::MatrixXd comparison =
        Eigen::MatrixXd::Zero(dimension - 1, dimension - 1);
    comparison.topLeftCorner(weak, weak) = -symmetric.cwiseAbs() - errors;
    comparison.diagonal().head(weak) = symmetric.diagonal() - errors.diagonal();
    const Eigen::Index tail = dimension - weak - 1;
    Eigen::MatrixXd coupling(tail, weak);
    if (tail > 0) {
        const auto tail_modes = index.modes.rightCols(tail);
        coupling = (tail_modes.transpose() * action).cwiseAbs() +
                   (tail_modes.transpose() * truncation).cwiseAbs();
        coupling.array() += noise;
        comparison.bottomLeftCorner(tail, weak) = -coupling;
        comparison.topRightCorner(weak, tail) = -coupling.transpose();
        comparison.diagonal().tail(tail) =
            index.curvatures.tail(tail).array() - index.resolution;
    }
    const double orthogonality =
        (index.modes.transpose() * index.modes -
         Eigen::MatrixXd::Identity(dimension, dimension))
            .norm();
    const double allowance =
        (orthogonality +
         64.0 * std::numeric_limits<double>::epsilon() * dimension) *
        (comparison.norm() + refined.action.norm() + refined.truncation.norm() +
         index.curvatures.norm());
    if (dimension > 1) {
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> lower(
            comparison, Eigen::EigenvaluesOnly);
        if (lower.info() != Eigen::Success) return out;
        out.positive_lower = lower.eigenvalues()(0) - allowance;
        if (weak > 1 && out.positive_lower <= 0.0)
            out.positive_lower =
                std::max(out.positive_lower,
                         rotatedPositiveRestrictionLowerBound(
                             symmetric, errors, coupling,
                             comparison.diagonal().tail(tail), allowance));
    }
    if (refine_lowest)
        out.negative_upper =
            index.modes.col(0).dot(refined.action.col(0)) +
            std::abs(index.modes.col(0).dot(refined.truncation.col(0))) +
            noise + allowance;
    out.first_order = out.negative_upper < 0.0 && out.positive_lower > 0.0;

    if (weak > 0 && out.negative_upper < 0.0) {
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(
            symmetric);
        if (spectrum.info() != Eigen::Success) {
            // The higher-order test did not finish. An unresolved
            // restriction certifies neither a saddle nor a minimum.
            out.first_order = false;
            return out;
        }
        const Eigen::VectorXd mode = spectrum.eigenvectors().col(0);
        const Eigen::VectorXd magnitude = mode.cwiseAbs();
        out.weak_error = magnitude.dot(errors * magnitude) + allowance;
        out.weak_lower = spectrum.eigenvalues()(0) - out.weak_error;
        out.weak_block_error = errors.norm() + allowance;
        if (weak == dimension - 1) {
            out.weak_block_lower = out.positive_lower;
        } else {
            const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> lower(
                comparison.topLeftCorner(weak, weak), Eigen::EigenvaluesOnly);
            if (lower.info() != Eigen::Success) {
                out.first_order = false;
                return out;
            }
            out.weak_block_lower = lower.eigenvalues()(0) - allowance;
            if (weak > 1 && out.weak_block_lower <= 0.0)
                out.weak_block_lower =
                    std::max(out.weak_block_lower,
                             rotatedPositiveRestrictionLowerBound(
                                 symmetric, errors, Eigen::MatrixXd(0, weak),
                                 Eigen::VectorXd(0), allowance));
        }
        // The entrywise envelope bounds this Rayleigh quotient without
        // assigning errors from other directions to it. Coupling to the
        // primary negative mode remains in the two-dimensional restriction.
        const double upper = spectrum.eigenvalues()(0) +
                             magnitude.dot(errors * magnitude) + allowance;
        Eigen::RowVectorXd cross_error =
            (index.modes.col(0).transpose() * truncation).cwiseAbs();
        cross_error.array() += noise;
        const double coupling =
            std::abs(index.modes.col(0).dot(action * mode)) +
            (cross_error * magnitude)(0) + allowance;
        Eigen::Matrix2d majorant;
        majorant << out.negative_upper, coupling, coupling, upper;
        if (!majorant.allFinite()) {
            out.first_order = false;
            return out;
        }
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> pair(
            majorant, Eigen::EigenvaluesOnly);
        if (pair.info() != Eigen::Success) {
            out.first_order = false;
            return out;
        }
        out.negative_pair_upper = pair.eigenvalues()(1) + allowance;
        out.higher_order = out.negative_pair_upper < 0.0;
        out.weak_higher_order = out.higher_order;
        if (out.higher_order) out.escape = positive_modes * mode;
    }
    return out;
}

/// The IRC's measured saddle, judged by the same certificate as a stored
/// stencil. Modes inside the coarse resolution are not left unresolved:
/// the Richardson pair along them decides, and a second negative that
/// the coarse stencil already resolves stays higher-order.
struct MeasuredIndexDecision {
    int negative = 0;
    int unresolved = 0;
    bool first_order = false;
    bool higher_order = false;
    double resolution = std::numeric_limits<double>::quiet_NaN();
};

/// `measured` is analyzeStencilIndex's.
template <typename Gradients>
MeasuredIndexDecision decideMeasuredIndex(
    const Eigen::MatrixXd& columns, const Eigen::VectorXd& positions,
    const Eigen::VectorXd& masses, double step, const Gradients& gradients,
    const Eigen::MatrixXd* measured = nullptr)
{
    MeasuredIndexDecision out;
    const StencilIndex index =
        analyzeStencilIndex(columns, positions, masses, measured);
    if (!index.valid) return out;
    out.resolution = index.resolution;
    for (Eigen::Index i = 0; i < index.curvatures.size(); ++i) {
        const double value = index.curvatures(i);
        if (value < -index.resolution)
            ++out.negative;
        else if (!(value > index.resolution))
            ++out.unresolved;
    }
    const StencilIndexCertificate certified =
        certifyStencilIndex(index, positions, masses, step, gradients);
    out.first_order = certified.first_order;
    out.higher_order = certified.higher_order;
    if (certified.first_order) {
        out.negative = 1;
        out.unresolved = 0;
    } else if (certified.higher_order) {
        if (out.negative < 2) out.negative = 2;
        // A weak mode the refinement proved negative is no longer
        // unresolved. A second negative the coarse stencil already
        // resolved leaves any other unresolved mode as it was.
        if (certified.weak_higher_order) out.unresolved = 0;
    }
    return out;
}

/// Where a search continues from a converged midpoint whose weak modes the
/// complete stencil cannot certify positive. The curvature of the softest
/// weak mode along itself changes at the Cartesian third derivative
/// d . (g(h) + g(-h) - 2 g(0)) / h^2 divided by its effective mass d^T M d.
/// Both that rate and the curvature bound use mass-weighted units.
/// The continuation runs along the mode, signed so
/// that the curvature rises, by the displacement expected to lift the
/// positive lower bound above zero with a tenth of the resolution as margin:
/// at least one stencil step when the bound permits, and at most `step_bound`.
struct WeakModeContinuation {
    bool valid = false;
    /// Unit Cartesian direction, signed so that the weak curvature rises.
    Eigen::VectorXd direction;
    double length = 0.0;
    /// Mass-weighted curvature change per Cartesian length, eV/(A^3 amu).
    double third = 0.0;
};

inline WeakModeContinuation boundedWeakModeContinuation(
    const Eigen::VectorXd& direction, double third, double step, double lower,
    double resolution, double step_bound)
{
    WeakModeContinuation out;
    if (direction.size() == 0 || !direction.allFinite() ||
        !(direction.norm() > 0.0) || !(step > 0.0) || !std::isfinite(step) ||
        !std::isfinite(third))
        return out;
    const double deficit = std::isfinite(lower) ? std::max(-lower, 0.0) : 0.0;
    const double lift = 2.0 * deficit + 0.1 * std::max(resolution, 0.0);
    const double length = std::abs(third) > 0.0
                              ? lift / std::abs(third)
                              : std::numeric_limits<double>::infinity();
    const double bound =
        std::isfinite(step_bound) && step_bound > 0.0 ? step_bound : 0.05;
    out.direction = (third < 0.0 ? -1.0 : 1.0) * direction.normalized();
    out.length = std::clamp(length, std::min(step, bound), bound);
    out.third = third;
    out.valid = true;
    return out;
}

inline WeakModeContinuation weakModeContinuation(
    const StencilIndexCertificate& certificate,
    const Eigen::VectorXd& centre_gradient, double resolution,
    double step_bound)
{
    const double h = certificate.weak_step;
    const double inverse_mass = certificate.weak_inverse_mass;
    const Eigen::VectorXd& d = certificate.weak_direction;
    if (d.size() != centre_gradient.size() ||
        certificate.weak_even.size() != d.size() || !(h > 0.0) ||
        !std::isfinite(h) || !centre_gradient.allFinite() ||
        !certificate.weak_even.allFinite() || !(inverse_mass > 0.0) ||
        !std::isfinite(inverse_mass))
        return {};
    const double third = 2.0 * inverse_mass *
                         d.dot(certificate.weak_even - centre_gradient) /
                         (h * h);
    return boundedWeakModeContinuation(d, third, h, certificate.positive_lower,
                                       resolution, step_bound);
}

/// A fresh two-mode restriction can reject index one. It cannot certify
/// index one because the unmeasured complement can contain negative modes.
struct NegativePairRejection {
    bool higher_order = false;
    double upper = std::numeric_limits<double>::infinity();
    WeakModeContinuation continuation;
};

template <typename Gradients>
NegativePairRejection rejectMeasuredNegativePair(
    const Eigen::MatrixXd& previous_cartesian_hessian,
    const Eigen::VectorXd& positions, const Eigen::VectorXd& masses,
    const Eigen::VectorXd& centre_gradient, double step, double step_bound,
    const Gradients& gradients)
{
    NegativePairRejection out;
    if (positions.size() < 6 || masses.size() * 3 != positions.size() ||
        centre_gradient.size() != positions.size() || !positions.allFinite() ||
        !masses.allFinite() || (masses.array() <= 0.0).any() ||
        !centre_gradient.allFinite() || !(step > 0.0) || !std::isfinite(step))
        return out;
    // The Hessian selects a physical basis at this geometry. Its curvatures
    // are proposals; only the fresh actions determine the rejection.
    const auto proposal =
        analyzeStencilIndex(previous_cartesian_hessian, positions, masses);
    if (!proposal.valid || proposal.modes.cols() < 2) return out;
    const Eigen::MatrixXd basis = proposal.modes.leftCols(2);
    const auto refined =
        refineWeakModes(positions, masses, basis, step, gradients);
    if (!refined.valid) return out;
    const Eigen::Matrix2d block = basis.transpose() * refined.action;
    const Eigen::Matrix2d symmetric = 0.5 * (block + block.transpose());
    const Eigen::Matrix2d projected_error =
        basis.cwiseAbs().transpose() * refined.truncation.cwiseAbs();
    const Eigen::Matrix2d error =
        0.5 * (projected_error + projected_error.transpose()) +
        (0.5 * (block - block.transpose())).cwiseAbs();
    const double gram_defect =
        (basis.transpose() * basis - Eigen::Matrix2d::Identity()).norm();
    const double allowance =
        (gram_defect + 64.0 * std::numeric_limits<double>::epsilon() *
                           static_cast<double>(positions.size())) *
        (symmetric.norm() + refined.action.norm() + refined.truncation.norm());
    if (!(gram_defect < 1.0) || !error.allFinite() || !std::isfinite(allowance))
        return out;
    Eigen::Matrix2d majorant = symmetric.cwiseAbs() + error;
    majorant.diagonal() = symmetric.diagonal() + error.diagonal();
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> spectrum(majorant);
    if (spectrum.info() != Eigen::Success) return out;
    // For abs(D) <= error, z^T (block + D) z is bounded by the
    // majorant evaluated at abs(z). A negative upper bound gives two negative
    // modes by restriction, conditional on the measured truncation envelope.
    out.upper = spectrum.eigenvalues()(1) + allowance;
    out.higher_order = out.upper < 0.0;
    if (!out.higher_order) return out;
    const Eigen::VectorXd direction = refined.directions.col(1);
    const double third = 2.0 * refined.inverse_mass(1) *
                         direction.dot(refined.even.col(1) - centre_gradient) /
                         (step * step);
    out.continuation = boundedWeakModeContinuation(
        direction, third, step, symmetric(1, 1) - error(1, 1) - allowance,
        error(1, 1) + allowance, step_bound);
    return out;
}

/// What the search does with the verdict of a complete stencil. A midpoint
/// with a second negative mode is left while `higher_order` allows it,
/// whether the coarse stencil resolves that mode or the refinement of the
/// weak block does, and returned with its verdict once the restarts are
/// spent. A weak second negative mode is not continued from: its force is
/// below the convergence threshold over the whole flat ridge, so a short
/// continuation leaves the midpoint on it. A midpoint whose weak modes are
/// only not
/// certified positive is continued from along the softest weak mode, at
/// most `maximum_continuations` times, and then returned with the verdict
/// recorded, so a run that cannot certify a flat or zero mode ends and says
/// so.
enum class StencilAction {
    Accept,
    LeaveHigherOrder,
    ContinueUncertified,
    AcceptUncertified
};

inline StencilAction nextStencilAction(bool higher_order,
                                       bool weak_higher_order,
                                       bool weak_uncertified,
                                       int& continuations,
                                       int maximum_continuations)
{
    if (higher_order) return StencilAction::LeaveHigherOrder;
    if (weak_higher_order) return StencilAction::AcceptUncertified;
    if (!weak_uncertified) return StencilAction::Accept;
    if (continuations < maximum_continuations) {
        ++continuations;
        return StencilAction::ContinueUncertified;
    }
    return StencilAction::AcceptUncertified;
}

/// Cartesian displacement of a central-difference stencil when the caller
/// names none, in the coordinate unit. A stencil on a learned potential
/// needs a step that keeps the noise of the gradient below the curvature
/// it resolves; 0.01 A does so for the potentials the drivers support.
inline constexpr double defaultStencilStep() noexcept
{
    return 0.01;
}

/// The requested stencil step, or the default when none was requested.
inline constexpr double stencilStepOrDefault(double requested) noexcept
{
    return requested > 0.0 ? requested : defaultStencilStep();
}

/// Step halvings while a weak block's error keeps falling. Truncation
/// error shrinks with the step, so an unbounded loop chases it to
/// underflow without ever signing the mode.
inline constexpr int forceStopAdaptiveStepReductions() noexcept
{
    return 4;
}

/// Refine the uncertainty that prevents a terminal decision. A weak block
/// whose own sign is unresolved gets a smaller stencil; a positive weak
/// block coupled to an unresolved complement gets another measured mode.
/// Identical Cartesian requests reuse their measured gradients. A smaller
/// step must reduce the whole weak-block error before another reduction is
/// tried; one positive Rayleigh bound does not resolve that block's sign.
template <typename Gradients>
StencilIndexCertificate certifyAdaptiveStencilIndex(
    const StencilIndex& index, const Eigen::VectorXd& positions,
    const Eigen::VectorXd& masses, double step, const Gradients& gradients,
    double noise_multiplier = 0.0)
{
    Eigen::MatrixXd retained_points(positions.size(), 0);
    Eigen::MatrixXd retained_gradients(0, positions.size());
    const auto measure = [&](const Eigen::MatrixXd& points) -> Eigen::MatrixXd {
        std::vector<Eigen::Index> slots(points.cols());
        std::vector<Eigen::Index> missing;
        const Eigen::Index held = retained_points.cols();
        for (Eigen::Index j = 0; j < points.cols(); ++j) {
            Eigen::Index found = 0;
            while (found < held && !(retained_points.col(found).array() ==
                                     points.col(j).array())
                                        .all())
                ++found;
            if (found == held) {
                const auto pending =
                    std::find_if(missing.begin(), missing.end(),
                                 [&](Eigen::Index candidate) {
                                     return (points.col(candidate).array() ==
                                             points.col(j).array())
                                         .all();
                                 });
                slots[j] = held + std::distance(missing.begin(), pending);
                if (pending == missing.end()) missing.push_back(j);
            } else {
                slots[j] = found;
            }
        }
        if (!missing.empty()) {
            Eigen::MatrixXd requests(points.rows(), missing.size());
            for (Eigen::Index j = 0; j < requests.cols(); ++j)
                requests.col(j) = points.col(missing[j]);
            const Eigen::MatrixXd measured = gradients(requests);
            if (measured.rows() != requests.cols() ||
                measured.cols() != requests.rows() || !measured.allFinite())
                return Eigen::MatrixXd::Constant(
                    points.cols(), points.rows(),
                    std::numeric_limits<double>::quiet_NaN());
            retained_points.conservativeResize(Eigen::NoChange,
                                               held + requests.cols());
            retained_gradients.conservativeResize(held + requests.cols(),
                                                  Eigen::NoChange);
            retained_points.rightCols(requests.cols()) = requests;
            retained_gradients.bottomRows(requests.cols()) = measured;
        }
        Eigen::MatrixXd result(points.cols(), points.rows());
        for (Eigen::Index j = 0; j < points.cols(); ++j)
            result.row(j) = retained_gradients.row(slots[j]);
        return result;
    };
    const auto stamp = [&](StencilIndexCertificate& cert) {
        cert.refinement_points = retained_points;
        cert.refinement_gradients = retained_gradients;
    };
    auto out = certifyStencilIndex(index, positions, masses, step, measure, 0,
                                   noise_multiplier);
    stamp(out);
    int step_reductions = 0;
    while (!out.first_order && !out.higher_order && out.negative_upper < 0.0 &&
           std::isfinite(out.weak_block_lower) &&
           std::isfinite(out.weak_block_error)) {
        Eigen::Index weak = out.refined_positive_modes;
        const bool smaller_step = out.weak_block_lower <= 0.0;
        if (smaller_step) {
            if (step_reductions >= forceStopAdaptiveStepReductions()) break;
            const double next = 0.5 * step;
            if (!(next > 0.0) || next == step) break;
            step = next;
            ++step_reductions;
        } else {
            if (weak + 1 >= index.curvatures.size()) break;
            ++weak;
        }
        auto refined = certifyStencilIndex(index, positions, masses, step,
                                           measure, weak, noise_multiplier);
        stamp(refined);
        if (refined.first_order || refined.higher_order) return refined;
        if (smaller_step && !(refined.weak_block_error < out.weak_block_error))
            break;
        out = std::move(refined);
    }
    stamp(out);
    return out;
}

/// Ritz curvatures of the mass-weighted Hessian on span(u, v), measured by
/// central differences of the gradient (four calls). By Courant--Fischer
/// the second-smallest curvature of the whole Hessian is at most the larger
/// Ritz curvature on any two-dimensional subspace, so a pair whose larger
/// Ritz curvature is below minus the finite-difference resolution proves a
/// second negative mode without the complete stencil. u and v are Cartesian
/// directions; the pair is orthonormalized in the mass-weighted metric.
struct PairRitzProbe {
    bool measured = false;
    double lower = 0.0;
    double upper = 0.0;
    /// Half the asymmetry of the measured 2 x 2 block.
    double asymmetry = 0.0;
    /// The four displaced points (columns) and their gradients (rows).
    Eigen::MatrixXd points;
    Eigen::MatrixXd gradients;
};

template <typename Gradients>
PairRitzProbe probePairRitz(const Eigen::VectorXd& center,
                            const Eigen::VectorXd& masses,
                            const Eigen::VectorXd& u, const Eigen::VectorXd& v,
                            double step, const Gradients& gradients)
{
    PairRitzProbe out;
    const Eigen::Index dof = center.size();
    if (masses.size() * 3 != dof || u.size() != dof || v.size() != dof ||
        !(step > 0.0) || !std::isfinite(step) || !std::isfinite(2.0 * step) ||
        !center.allFinite() || !masses.allFinite() || !u.allFinite() ||
        !v.allFinite() || (masses.array() <= 0.0).any())
        return out;
    const Eigen::VectorXd root = cartesianMassRoots(masses);
    Eigen::VectorXd yu = root.cwiseProduct(u);
    if (!(yu.norm() > 0.0)) return out;
    yu.normalize();
    Eigen::VectorXd yv = root.cwiseProduct(v);
    yv -= yu.dot(yv) * yu;
    if (!(yv.norm() > 1e-8)) return out;
    yv.normalize();
    const Eigen::VectorXd xu = yu.cwiseQuotient(root);
    const Eigen::VectorXd xv = yv.cwiseQuotient(root);
    const Eigen::VectorXd du = step * xu;
    const Eigen::VectorXd dv = step * xv;
    const Eigen::VectorXd pu = center + du;
    const Eigen::VectorXd pv = center + dv;
    const Eigen::VectorXd mu = center - du;
    const Eigen::VectorXd mv = center - dv;
    // A step that does not move the stored coordinates produces a false
    // zero curvature. An overflowing step is not a sample either.
    if (!du.allFinite() || !dv.allFinite() || !pu.allFinite() ||
        !pv.allFinite() || !mu.allFinite() || !mv.allFinite() ||
        (pu - center).squaredNorm() == 0.0 ||
        (pv - center).squaredNorm() == 0.0)
        return out;
    out.points.resize(dof, 4);
    out.points.col(0) = pu;
    out.points.col(1) = mu;
    out.points.col(2) = pv;
    out.points.col(3) = mv;
    out.gradients = gradients(out.points);
    if (out.gradients.rows() != 4 || out.gradients.cols() != dof ||
        !out.gradients.allFinite())
        return out;
    // H_mw y = M^{-1/2} H x, H x by the central difference.
    const Eigen::VectorXd hu =
        ((out.gradients.row(0) - out.gradients.row(1)).transpose() /
         (2.0 * step))
            .cwiseQuotient(root);
    const Eigen::VectorXd hv =
        ((out.gradients.row(2) - out.gradients.row(3)).transpose() /
         (2.0 * step))
            .cwiseQuotient(root);
    const double a = yu.dot(hu);
    const double d = yv.dot(hv);
    const double b_uv = yu.dot(hv);
    const double b_vu = yv.dot(hu);
    const double b = 0.5 * (b_uv + b_vu);
    const double radius = std::hypot(0.5 * (a - d), b);
    out.lower = 0.5 * (a + d) - radius;
    out.upper = 0.5 * (a + d) + radius;
    out.asymmetry = 0.5 * std::abs(b_uv - b_vu);
    out.measured = std::isfinite(out.lower) && std::isfinite(out.upper);
    return out;
}

/// Ritz curvatures of the mass-weighted Hessian on the span of several
/// Cartesian directions, measured by central differences of the gradient,
/// two calls per retained direction. The directions are orthonormalized
/// in the mass-weighted metric in the order given and a direction inside
/// the span of the earlier ones is dropped. By Courant--Fischer the i-th
/// smallest curvature of the whole Hessian is at most the i-th Ritz
/// curvature, so a second Ritz curvature below minus the measurement's
/// asymmetry proves a second negative mode without the complete stencil.
struct SubspaceRitzProbe {
    bool measured = false;
    /// Ascending Ritz curvatures.
    Eigen::VectorXd values;
    /// Ritz vectors as unit Cartesian directions, one column per value.
    Eigen::MatrixXd directions;
    /// Half the largest asymmetry of the measured block.
    double asymmetry = 0.0;
    /// Mass-weighted orthonormal basis measured (dof x m).
    Eigen::MatrixXd basis;
    /// The displaced points (columns) and their gradients (rows): the plus
    /// and the minus displacement of each basis column in turn.
    Eigen::MatrixXd points;
    Eigen::MatrixXd gradients;
};

template <typename Gradients>
SubspaceRitzProbe probeSubspaceRitz(const Eigen::VectorXd& center,
                                    const Eigen::VectorXd& masses,
                                    const Eigen::MatrixXd& candidates,
                                    double step, const Gradients& gradients)
{
    SubspaceRitzProbe out;
    const Eigen::Index dof = center.size();
    if (masses.size() * 3 != dof || candidates.rows() != dof ||
        candidates.cols() == 0 || !(step > 0.0) || !std::isfinite(step) ||
        !std::isfinite(2.0 * step) || !center.allFinite() ||
        !masses.allFinite() || !candidates.allFinite() ||
        (masses.array() <= 0.0).any())
        return out;
    const Eigen::VectorXd root = cartesianMassRoots(masses);
    std::vector<Eigen::VectorXd> kept;
    for (Eigen::Index c = 0; c < candidates.cols(); ++c) {
        Eigen::VectorXd y = root.cwiseProduct(candidates.col(c));
        if (!(y.norm() > 0.0)) continue;
        y.normalize();
        for (int pass = 0; pass < 2; ++pass)
            for (const auto& k: kept)
                y -= k.dot(y) * k;
        if (!(y.norm() > 1e-8)) continue;
        y.normalize();
        kept.push_back(y);
    }
    const Eigen::Index m = static_cast<Eigen::Index>(kept.size());
    if (m == 0) return out;
    out.basis.resize(dof, m);
    out.points.resize(dof, 2 * m);
    for (Eigen::Index j = 0; j < m; ++j) {
        out.basis.col(j) = kept[static_cast<std::size_t>(j)];
        const Eigen::VectorXd x = out.basis.col(j).cwiseQuotient(root);
        const Eigen::VectorXd move = step * x;
        const Eigen::VectorXd plus = center + move;
        const Eigen::VectorXd minus = center - move;
        if (!x.allFinite() || !move.allFinite() || !plus.allFinite() ||
            !minus.allFinite() || (plus - center).squaredNorm() == 0.0)
            return out;
        out.points.col(2 * j) = plus;
        out.points.col(2 * j + 1) = minus;
    }
    out.gradients = gradients(out.points);
    if (out.gradients.rows() != 2 * m || out.gradients.cols() != dof ||
        !out.gradients.allFinite())
        return out;
    // H_mw y_j = M^{-1/2} H x_j by the central difference.
    Eigen::MatrixXd actions(dof, m);
    for (Eigen::Index j = 0; j < m; ++j)
        actions.col(j) =
            ((out.gradients.row(2 * j) - out.gradients.row(2 * j + 1))
                 .transpose() /
             (2.0 * step))
                .cwiseQuotient(root);
    const Eigen::MatrixXd block = out.basis.transpose() * actions;
    const Eigen::MatrixXd symmetric = 0.5 * (block + block.transpose());
    out.asymmetry = 0.5 * (block - block.transpose()).cwiseAbs().maxCoeff();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(symmetric);
    if (spectrum.info() != Eigen::Success) return out;
    out.values = spectrum.eigenvalues();
    out.directions.resize(dof, m);
    for (Eigen::Index j = 0; j < m; ++j) {
        Eigen::VectorXd direction =
            (out.basis * spectrum.eigenvectors().col(j)).cwiseQuotient(root);
        const double norm = direction.norm();
        out.directions.col(j) = norm > 0.0 ? direction / norm : direction;
    }
    out.measured = out.values.allFinite() && out.directions.allFinite() &&
                   std::isfinite(out.asymmetry);
    return out;
}

/// Every terminal saddle search. The force-stop certificate does not
/// branch on this value: dimer, min-mode, NEB and OCI-NEB share one plan.
enum class SaddleSearchFamily { Dimer, MinMode, Neb, OciNeb };

/// What the caller already knows about the stopped geometry. The family
/// does not change the plan: dimer, min-mode, NEB and OCI-NEB share it,
/// and a cell name is not an input.
struct ForceStopStencilQuery {
    SaddleSearchFamily family = SaddleSearchFamily::Dimer;
    /// The caller asked for the index certificate. A search that was not
    /// asked returns the geometry whose true force is under tolerance and
    /// spends no further evaluation on it; the index of that geometry is
    /// then a separate validation.
    bool requested = false;
    /// A later saddle stage owns the index. This stage's force stop is
    /// not the certificate.
    bool following_stage_owns_certificate = false;
    /// Finite-difference columns at this geometry were already paid for.
    bool columns_already_measured = false;
};

/// What happens once a true force is already under tolerance.
/// Without a request nothing is measured and the force stop is the result.
/// With one, a stencil is measured and certifies the geometry. The force
/// loop does not start again. More than one negative mode is refined along
/// the soft modes only, then measured again.
/// A following saddle does not buy that stencil: the columns measured
/// on the band end unresolved, and the saddle measures its own stencil
/// after it moves. Columns already in hand are not requested again.
struct ForceStopStencilPlan {
    bool measure_stencil = true;
    bool resume_force_loop = false;
    bool refine_soft_modes = true;
    /// Do not measure. The following saddle certifies the point it reaches.
    bool defer_certificate = false;
    /// A prior measurement at this geometry stands. `measure` is not
    /// called for those columns.
    bool reuse_columns = false;
    /// The prior measurement, when it does not certify, is the following
    /// stage's starting data.
    bool hand_off = false;
};

struct ForceStopMeasurement {
    bool measured = false;
    bool first_order = false;
    bool higher_order = false;
    int calls = 0;
    /// Cartesian Hessian actions, one column per coordinate. Empty when
    /// the caller only counted the index.
    Eigen::MatrixXd hessian;
    /// Lowest Cartesian modes, one column each, lowest curvature first.
    /// Empty until a stencil produced them.
    Eigen::MatrixXd lowest_modes;
    /// Stencil geometries (columns) and gradients (rows) already paid for.
    Eigen::VectorXd center;
    Eigen::MatrixXd positions;
    Eigen::MatrixXd gradients;
    Eigen::VectorXd energies;
    double step = 0.0;
};

struct ForceStopCertificateResult {
    bool certified = false;
    bool measured = false;
    bool first_order = false;
    bool higher_order = false;
    int measurements = 0;
    int soft_refinements = 0;
    int calls = 0;
    bool resume_force_loop = false;
    /// The stencil is still higher-order after the soft-mode refinements.
    /// Every search leaves that point along its extra negative mode and
    /// certifies the point it reaches. A following saddle owns the escape
    /// when the band handed the stencil off.
    bool needs_min_mode_escape = false;
    /// This stage did not measure. The following saddle certifies.
    bool deferred_to_following_stage = false;
    /// The measurement was a prior stencil at this geometry. Its columns
    /// were not requested again.
    bool reused_columns = false;
    /// A following saddle receives `handed`.
    bool hand_off = false;
    ForceStopMeasurement handed;
};

/// A measured stencil that is not index-one. Higher-order and unresolved
/// both qualify: neither certifies the stopped geometry.
inline bool forceStopMeasurementInconclusiveOrHigher(
    const ForceStopMeasurement& measured) noexcept
{
    return measured.measured && !measured.first_order;
}

/// How many soft-mode refinements follow a higher-order stencil.
/// One walk, then a fresh stencil. A second walk was still higher-order
/// on the cells that needed an escape, and it paid another full stencil.
inline constexpr int forceStopSoftRefinementLimit() noexcept
{
    return 1;
}

/// `refine` returns this when the soft-mode walk itself reached an
/// index-one point inside the force tolerance. The certificate accepts
/// that point. Another full stencil is not started: the walk already
/// measured the modes, and a fresh 3N stencil after the report line is
/// what kept a converged search from printing its call total.
inline constexpr int forceStopRefinementCertified() noexcept
{
    return 0;
}

/// `refine` returns this when the soft-mode walk is still higher-order.
/// The low modes were measured, so another full Cartesian stencil is not
/// started. The certificate refines again or leaves along the extra mode.
inline constexpr int forceStopRefinementStillHigher() noexcept
{
    return -2;
}

/// Two geometries share one stencil when a later request has not moved.
inline bool sameStencilGeometry(const Eigen::VectorXd& first,
                                const Eigen::VectorXd& second) noexcept
{
    if (first.size() == 0 || first.size() != second.size() ||
        !first.allFinite() || !second.allFinite())
        return false;
    return (first - second).norm() <=
           1e-8 * (1.0 + std::max(first.norm(), second.norm()));
}

/// Min-mode escapes after a higher-order certificate, for every search.
inline constexpr int forceStopMinModeEscapes() noexcept
{
    return 16;
}

inline ForceStopStencilPlan planForceStopStencil(ForceStopStencilQuery query)
{
    ForceStopStencilPlan plan;
    // The family is recorded so a caller can show the plan does not
    // branch on it. It is not a switch.
    (void)query.family;
    if (!query.requested) {
        plan.measure_stencil = false;
        plan.refine_soft_modes = false;
        return plan;
    }
    if (query.columns_already_measured) {
        plan.measure_stencil = false;
        plan.reuse_columns = true;
        plan.refine_soft_modes = !query.following_stage_owns_certificate;
        plan.hand_off = query.following_stage_owns_certificate;
        return plan;
    }
    if (query.following_stage_owns_certificate) {
        // The band stencil on a following saddle is not the certificate.
        // It ends with unresolved modes and is measured again after the
        // saddle moves. Hand the climbing image over and measure once,
        // at the final saddle.
        plan.measure_stencil = false;
        plan.refine_soft_modes = false;
        plan.defer_certificate = true;
        plan.hand_off = true;
    }
    return plan;
}

inline ForceStopStencilPlan planForceStopStencil(SaddleSearchFamily family,
                                                 bool requested)
{
    ForceStopStencilQuery query;
    query.family = family;
    query.requested = requested;
    return planForceStopStencil(query);
}

/// True when the plan spends evaluations on an index certificate at this
/// stage: a stencil to measure, or stored columns to read.
inline bool forceStopCertificatePlanned(
    const ForceStopStencilPlan& plan) noexcept
{
    return plan.measure_stencil || plan.reuse_columns;
}

/// True when `query` is a column already stored at `held`. A later
/// certificate at an unchanged geometry uses the stored gradient.
inline Eigen::Index forceStopHeldColumn(const Eigen::MatrixXd& held,
                                        const Eigen::VectorXd& query,
                                        double relative = 1e-6)
{
    if (held.rows() != query.size() || held.cols() == 0 || !query.allFinite())
        return -1;
    Eigen::Index nearest = -1;
    double best = std::numeric_limits<double>::infinity();
    for (Eigen::Index col = 0; col < held.cols(); ++col) {
        if (!held.col(col).allFinite()) continue;
        const double distance = (held.col(col) - query).norm();
        if (distance < best) {
            best = distance;
            nearest = col;
        }
    }
    if (nearest < 0 || !(best <= relative * (1.0 + query.norm()))) return -1;
    return nearest;
}

/// Lowest Cartesian modes of a measured spectrum, lowest curvature first.
inline Eigen::MatrixXd forceStopLowestModes(const StencilIndex& index,
                                            const Eigen::VectorXd& masses,
                                            Eigen::Index count)
{
    if (!index.valid || index.modes.cols() == 0 || count <= 0) return {};
    const Eigen::Index dof = index.modes.rows();
    const Eigen::Index n = std::min(count, index.modes.cols());
    if (dof == 0 || masses.size() * 3 != dof || !masses.allFinite() ||
        (masses.array() <= 0.0).any() || !index.modes.leftCols(n).allFinite())
        return {};
    const Eigen::VectorXd root = cartesianMassRoots(masses);
    Eigen::MatrixXd cartesian(dof, n);
    for (Eigen::Index j = 0; j < n; ++j) {
        Eigen::VectorXd direction = index.modes.col(j).cwiseQuotient(root);
        const double norm = direction.norm();
        cartesian.col(j) = norm > 0.0 ? direction / norm : direction;
    }
    return cartesian;
}

/// An unmeasured stop is uncertified. `0fa3c694` returned there.
/// Certification is the measured stencil reporting one negative mode.
inline bool forceStopStencilCertifies(bool measured, bool first_order) noexcept
{
    return measured && first_order;
}

/// One certificate for every search. `measure` reads one stencil at the
/// stopped geometry. `refine` moves only along the soft modes of a
/// higher-order stencil. It returns a negative value when it cannot,
/// `forceStopRefinementStillHigher()` when the low modes are still
/// higher-order and a full stencil would only repeat that,
/// `forceStopRefinementCertified()` when the walk reached an index-one
/// point inside the force tolerance, and a positive call count when the
/// point has to be measured again. A higher-order result that survives
/// that walk sets `needs_min_mode_escape`. The force loop is not resumed.
/// A following saddle defers the stencil. A prior measurement at this
/// geometry is the hand-off: its columns are not requested again, and an
/// inconclusive or higher-order reading is given to that saddle.
template <typename Measure, typename Refine>
ForceStopCertificateResult runForceStopCertificate(
    Measure measure, Refine refine, ForceStopStencilPlan plan,
    const ForceStopMeasurement* prior = nullptr)
{
    ForceStopCertificateResult out;
    out.resume_force_loop = plan.resume_force_loop;
    const auto finish = [&]() {
        out.needs_min_mode_escape =
            out.measured && out.higher_order && !out.certified && !out.hand_off;
        return out;
    };
    const bool have_prior =
        plan.reuse_columns && prior != nullptr && prior->measured;
    if (plan.defer_certificate && !have_prior) {
        out.deferred_to_following_stage = true;
        out.hand_off = true;
        return out;
    }
    bool measure_now = true;
    for (int pass = 0;; ++pass) {
        if (measure_now) {
            ForceStopMeasurement got;
            if (pass == 0 && have_prior) {
                const bool inconclusive = prior->measured &&
                                          !prior->first_order &&
                                          !prior->higher_order;
                const bool hand_reading =
                    plan.hand_off &&
                    (inconclusive || prior->higher_order || prior->first_order);
                // The stored columns are the measurement. A final stage
                // whose prior is only unresolved still asks `measure` for
                // new displacements; that callback must not repeat these
                // columns.
                if (hand_reading || prior->first_order || prior->higher_order) {
                    got = *prior;
                    got.calls = 0;
                    out.reused_columns = true;
                } else if (plan.measure_stencil) {
                    got = measure();
                    out.reused_columns = true;
                } else {
                    got = *prior;
                    got.calls = 0;
                    out.reused_columns = true;
                }
            } else {
                if (!plan.measure_stencil && pass == 0) return finish();
                got = measure();
            }
            out.measured = got.measured;
            out.higher_order = got.higher_order;
            out.first_order =
                got.measured && got.first_order && !got.higher_order;
            out.measurements += 1;
            out.calls += got.calls;
            if (pass == 0) out.handed = got;
            const bool inconclusive =
                got.measured && !out.first_order && !out.higher_order;
            if (plan.hand_off && pass == 0 && have_prior &&
                (inconclusive || got.higher_order)) {
                out.hand_off = true;
                out.certified = false;
                out.handed = got;
                out.handed.calls = 0;
                return finish();
            }
            if (forceStopStencilCertifies(got.measured, out.first_order)) {
                out.certified = true;
                return finish();
            }
        }
        measure_now = true;
        const bool refine_now = plan.refine_soft_modes && out.measured &&
                                out.higher_order &&
                                pass < forceStopSoftRefinementLimit();
        if (!refine_now) return finish();
        const int spent = refine();
        if (spent == forceStopRefinementStillHigher()) {
            out.soft_refinements += 1;
            out.measured = true;
            out.higher_order = true;
            out.first_order = false;
            out.certified = false;
            measure_now = false;
            continue;
        }
        if (spent < 0) return finish();
        out.soft_refinements += 1;
        if (spent == forceStopRefinementCertified()) {
            out.certified = true;
            out.first_order = true;
            out.higher_order = false;
            return finish();
        }
        out.calls += spent;
    }
}

}  // namespace gpr::optim

#endif
