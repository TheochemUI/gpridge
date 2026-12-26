// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "../../../gpr/optimization/CartesianMasses.h"
#include "../../../gpr/optimization/FragmentRotations.h"
#include "../../../gpr/optimization/PhysicalCurvatureBasis.h"
#include "../../../gpr/optimization/StencilIndex.h"

namespace {

TEST(CartesianMasses, PreservesAtomOrderAndRejectsMismatchedModes)
{
    const Eigen::Vector2d masses(4.0, 9.0);
    Eigen::Matrix<double, 6, 1> root;
    root << 2.0, 2.0, 2.0, 3.0, 3.0, 3.0;
    EXPECT_EQ(gpr::optim::cartesianMasses(masses), root.cwiseAbs2());
    EXPECT_EQ(gpr::optim::cartesianMassRoots(masses), root);
    gpr::optim::StencilIndex index;
    index.valid = true;
    index.modes = root;
    const auto modes = gpr::optim::forceStopLowestModes(index, masses, 1);
    ASSERT_EQ(modes.cols(), 1);
    EXPECT_EQ(modes.col(0), Eigen::VectorXd::Ones(6).normalized());
    for (const double bad:
         {0.0, -1.0, std::numeric_limits<double>::infinity()}) {
        EXPECT_EQ(gpr::optim::forceStopLowestModes(index,
                                                   Eigen::Vector2d(4.0, bad), 1)
                      .size(),
                  0);
    }
    EXPECT_EQ(
        gpr::optim::forceStopLowestModes(index, Eigen::VectorXd::Ones(1), 1)
            .size(),
        0);
}

// Four unit-mass atoms and a surface written in the six vibrational
// coordinates q = V^T (x - x_ref) of the mass-weighted complement of rigid
// motion: a negative mode, a weak mode whose curvature a + b q2 changes along
// the valley coordinate q2, a valley curvature, a mode just above the sign
// resolution, two stiff modes, and a quartic coupling g q1^3 q3 whose
// truncation error couples the weak direction to the mode above the
// resolution at the size g h^2 / 4.
struct WeakModeSurface {
    static constexpr Eigen::Index atoms = 4;
    static constexpr Eigen::Index dof = 3 * atoms;
    Eigen::VectorXd masses = Eigen::VectorXd::Ones(atoms);
    Eigen::VectorXd reference;
    Eigen::MatrixXd vibrational;
    double weak_curvature;  // a
    double slope;           // b
    double coupling;        // g
    double complement_curvature;
    /// Cubic term c q1^3 / 3 along the weak mode: its curvature a + 2 c q1
    /// changes along the mode itself at the rate 2 c.
    double cubic;

    WeakModeSurface(double a, double b, double g, double c = 0.0,
                    double complement = 1.0e-3)
        : weak_curvature(a),
          slope(b),
          coupling(g),
          complement_curvature(complement),
          cubic(c)
    {
        reference.resize(dof);
        reference << 0.0, 0.0, 0.0, 1.1, 0.1, 0.0, 0.2, 1.0, 0.1, 0.1, 0.3, 1.2;
        const Eigen::MatrixXd rigid =
            gpr::optim::massWeightedRigidMotions(reference, masses);
        const Eigen::JacobiSVD<Eigen::MatrixXd> svd(rigid, Eigen::ComputeFullU);
        vibrational = svd.matrixU().rightCols(dof - 6);
    }

    Eigen::VectorXd position(double valley, double along = 0.0) const
    {
        Eigen::VectorXd q = Eigen::VectorXd::Zero(dof - 6);
        q(1) = along;
        q(2) = valley;
        return reference + vibrational * q;
    }

    Eigen::VectorXd gradient(const Eigen::VectorXd& x) const
    {
        const Eigen::VectorXd q = vibrational.transpose() * (x - reference);
        Eigen::VectorXd g(6);
        g(0) = -q(0);
        g(1) = (weak_curvature + slope * q(2)) * q(1) + cubic * q(1) * q(1) +
               3.0 * coupling * q(1) * q(1) * q(3);
        g(2) = 0.02 * q(2) + 0.5 * slope * q(1) * q(1);
        g(3) = complement_curvature * q(3) + coupling * q(1) * q(1) * q(1);
        g(4) = 1.5 * q(4);
        g(5) = 2.0 * q(5);
        return vibrational * g;
    }

    gpr::optim::StencilIndex indexAt(const Eigen::VectorXd& center,
                                     double step) const
    {
        Eigen::MatrixXd columns(dof, dof);
        for (Eigen::Index j = 0; j < dof; ++j) {
            Eigen::VectorXd e = Eigen::VectorXd::Zero(dof);
            e(j) = step;
            columns.col(j) =
                (gradient(center + e) - gradient(center - e)) / (2.0 * step);
        }
        auto index = gpr::optim::analyzeStencilIndex(columns, center, masses);
        // Fix the arbitrary eigenvector sign against the analytic q1 axis.
        if (index.valid && index.modes.col(1).dot(vibrational.col(1)) < 0.0)
            index.modes.col(1) *= -1.0;
        return index;
    }

    // The stencil columns and the certificate at `valley`, refined once at
    // the stencil step as the search refines a complete stencil.
    gpr::optim::StencilIndexCertificate certifyAt(
        const Eigen::VectorXd& center, double step,
        gpr::optim::StencilIndex* out = nullptr) const
    {
        const auto stencil = indexAt(center, step);
        if (out != nullptr) *out = stencil;
        const auto gradients = [&](const Eigen::MatrixXd& points) {
            Eigen::MatrixXd rows(points.cols(), dof);
            for (Eigen::Index i = 0; i < points.cols(); ++i)
                rows.row(i) = gradient(points.col(i)).transpose();
            return rows;
        };
        return gpr::optim::certifyStencilIndex(stencil, center, masses, step,
                                               gradients);
    }

    gpr::optim::StencilIndexCertificate certify(
        double valley, double step,
        gpr::optim::StencilIndex* out = nullptr) const
    {
        return certifyAt(position(valley), step, out);
    }
};

gpr::optim::StencilIndexCertificate weakCertificate(
    const Eigen::VectorXd& direction, double third, double step,
    double positive_lower)
{
    gpr::optim::StencilIndexCertificate certificate;
    certificate.negative_upper = -1.0;
    certificate.positive_lower = positive_lower;
    certificate.refined_positive_modes = 1;
    certificate.weak_direction = direction;
    // g(h) + g(-h) - 2 g(0) = third h^2 along the mode, so the mean of the
    // pair sits third h^2 / 2 above the centre gradient along it.
    certificate.weak_even = 0.5 * third * step * step * direction;
    certificate.weak_step = step;
    return certificate;
}

}  // namespace

TEST(StencilIndex, FreshNegativePairRejectsWithEightGradients)
{
    const WeakModeSurface surface(-1.0e-3, 0.0, 0.0, 0.05);
    constexpr double step = 0.001;
    const auto proposal = surface.indexAt(surface.reference, step);
    Eigen::Index calls = 0;
    const auto gradients = [&](const Eigen::MatrixXd& points) {
        calls += points.cols();
        Eigen::MatrixXd rows(points.cols(), points.rows());
        for (Eigen::Index i = 0; i < points.cols(); ++i)
            rows.row(i) = surface.gradient(points.col(i)).transpose();
        return rows;
    };
    const auto rejection = gpr::optim::rejectMeasuredNegativePair(
        proposal.hessian, surface.reference, surface.masses,
        surface.gradient(surface.reference), step, 0.05, gradients);
    EXPECT_EQ(calls, 8);
    ASSERT_TRUE(rejection.higher_order);
    EXPECT_LT(rejection.upper, 0.0);
    ASSERT_TRUE(rejection.continuation.valid);
    EXPECT_GT(rejection.continuation.direction.dot(surface.vibrational.col(1)),
              0.999999);
    EXPECT_NEAR(rejection.continuation.length, 0.02, 1e-8);
}

TEST(StencilIndex, NegativePairProposalCannotReplaceFreshCurvature)
{
    const WeakModeSurface proposal_surface(-1.0e-3, 0.0, 0.0);
    const auto proposal =
        proposal_surface.indexAt(proposal_surface.reference, 0.001);
    const Eigen::MatrixXd& basis = proposal.modes;
    for (bool unseen_negative: {false, true}) {
        Eigen::VectorXd values = proposal.curvatures;
        values(1) = 1.0e-3;
        if (unseen_negative) values(2) = -0.5;
        const Eigen::MatrixXd hessian =
            basis * values.asDiagonal() * basis.transpose();
        Eigen::Index calls = 0;
        const auto gradients = [&](const Eigen::MatrixXd& points) {
            calls += points.cols();
            return Eigen::MatrixXd(
                (hessian * (points.colwise() - proposal_surface.reference))
                    .transpose());
        };
        const auto rejection = gpr::optim::rejectMeasuredNegativePair(
            proposal.hessian, proposal_surface.reference,
            proposal_surface.masses,
            Eigen::VectorXd::Zero(proposal_surface.dof), 0.001, 0.05,
            gradients);
        EXPECT_EQ(calls, 8);
        EXPECT_FALSE(rejection.higher_order);
        EXPECT_FALSE(rejection.continuation.valid);
        // Either outcome requires the full stencil: this restriction sees
        // the same signs with or without the second negative mode outside it.
        EXPECT_GT(rejection.upper, 0.0);
    }
}

TEST(StencilIndex, NegativePairContinuationPreservesMassUnits)
{
    const WeakModeSurface geometry(-1e-4, 0.0, 0.0);
    Eigen::VectorXd masses(4);
    masses << 1.0, 12.0, 16.0, 2.0;
    const Eigen::MatrixXd rigid =
        gpr::optim::massWeightedRigidMotions(geometry.reference, masses);
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(rigid, Eigen::ComputeFullU);
    const Eigen::MatrixXd basis = svd.matrixU().rightCols(6);
    Eigen::VectorXd root(12);
    for (Eigen::Index i = 0; i < 12; ++i)
        root(i) = std::sqrt(masses(i / 3));
    Eigen::VectorXd values(6);
    values << -1.0, -1e-4, 0.02, 0.1, 1.5, 2.0;
    const Eigen::MatrixXd hessian = root.asDiagonal() * basis *
                                    values.asDiagonal() * basis.transpose() *
                                    root.asDiagonal();
    const Eigen::VectorXd direction =
        basis.col(1).cwiseQuotient(root).normalized();
    const auto gradients = [&](const Eigen::MatrixXd& points) {
        Eigen::MatrixXd rows(points.cols(), points.rows());
        for (Eigen::Index i = 0; i < points.cols(); ++i) {
            const Eigen::VectorXd delta = points.col(i) - geometry.reference;
            const double x = direction.dot(delta);
            rows.row(i) =
                (hessian * delta + 0.05 * x * x * direction).transpose();
        }
        return rows;
    };
    const auto measure = [&](double mass_scale) {
        return gpr::optim::rejectMeasuredNegativePair(
            hessian, geometry.reference, Eigen::VectorXd(mass_scale * masses),
            Eigen::VectorXd::Zero(12), 0.001, 0.05, gradients);
    };
    const auto base = measure(1.0);
    const auto scaled = measure(7.0);
    ASSERT_TRUE(base.higher_order);
    ASSERT_TRUE(scaled.higher_order);
    ASSERT_TRUE(base.continuation.valid);
    ASSERT_TRUE(scaled.continuation.valid);
    EXPECT_NEAR(base.upper, 7.0 * scaled.upper, 1e-11);
    EXPECT_LT(
        (base.continuation.direction - scaled.continuation.direction).norm(),
        1e-10);
    EXPECT_NEAR(base.continuation.length, scaled.continuation.length, 1e-10);
    EXPECT_GT(base.continuation.length, 0.001);
    EXPECT_LT(base.continuation.length, 0.05);
}

TEST(StencilIndex, FlatModeBelowItsCouplingIsUncertifiedUntilTheValleyLiftsIt)
{
    constexpr double h = 0.01;
    // g h^2 / 4 = 3e-4 is the coupling of the weak direction to the stiff
    // complement; the weak curvature is 1e-4 at the origin and rises by
    // b q2 along the valley.
    const WeakModeSurface surface(1.0e-4, 0.04, 12.0);
    gpr::optim::StencilIndex index;
    const auto first = surface.certify(0.0, h, &index);
    ASSERT_TRUE(index.valid);
    EXPECT_LT(index.curvatures(0), -0.5);
    EXPECT_LT(first.negative_upper, 0.0);
    ASSERT_GT(first.refined_positive_modes, 0);
    EXPECT_FALSE(first.first_order);
    EXPECT_FALSE(first.higher_order);
    EXPECT_LE(first.positive_lower, 0.0);
    // The certificate carries the stencil's softest weak mode (unit masses,
    // so its Cartesian direction is the mode itself) and its refinement
    // pair. The quartic coupling mixes a few percent of the mode above the
    // resolution into it, so it is the stencil's eigenvector, not q1.
    ASSERT_EQ(first.weak_direction.size(), WeakModeSurface::dof);
    EXPECT_NEAR(first.weak_direction.norm(), 1.0, 1e-12);
    EXPECT_NEAR(std::abs(first.weak_direction.dot(index.modes.col(1))), 1.0,
                1e-12);
    EXPECT_GT(std::abs(first.weak_direction.dot(surface.vibrational.col(1))),
              0.9);
    EXPECT_EQ(first.weak_step, h);
    const Eigen::VectorXd centre = surface.position(0.0);
    const Eigen::VectorXd pair_mean =
        0.5 * (surface.gradient(centre + h * first.weak_direction) +
               surface.gradient(centre - h * first.weak_direction));
    ASSERT_EQ(first.weak_even.size(), WeakModeSurface::dof);
    EXPECT_LT((first.weak_even - pair_mean).norm(), 1e-12);
    // A short distance along the valley the weak curvature exceeds the
    // coupling: either it leaves the weak band or its bound is positive.
    const auto second = surface.certify(0.1, h);
    EXPECT_TRUE(second.first_order);
    EXPECT_GT(second.positive_lower, 0.0);
}

TEST(StencilIndex, ExactlyZeroModeIsNeverCertified)
{
    constexpr double h = 0.01;
    const WeakModeSurface surface(0.0, 0.0, 12.0);
    for (double valley: {0.0, 0.05, 0.1}) {
        const auto verdict = surface.certify(valley, h);
        ASSERT_GT(verdict.refined_positive_modes, 0);
        EXPECT_FALSE(verdict.first_order);
        EXPECT_FALSE(verdict.higher_order);
        EXPECT_LE(verdict.positive_lower, 0.0);
    }
}

TEST(StencilIndex, ClearlyPositiveWeakModeIsCertified)
{
    constexpr double h = 0.01;
    // Curvature 3e-3 against a coupling of 3e-4.
    const WeakModeSurface surface(3.0e-3, 0.0, 12.0);
    const auto verdict = surface.certify(0.0, h);
    EXPECT_TRUE(verdict.first_order);
    EXPECT_GT(verdict.positive_lower, 0.0);
}

TEST(StencilIndex, ContinuationRunsWhereTheWeakCurvatureRises)
{
    constexpr Eigen::Index dof = 6;
    constexpr double h = 0.01;
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(dof);
    direction(2) = 1.0;
    const Eigen::VectorXd centre_gradient = Eigen::VectorXd::Zero(dof);
    // A deficit of 0.01 below zero at resolution 0.01 needs a lift of
    // 0.021; at a rate of 1 per Angstrom that is 0.021 A, inside
    // [h, 0.05].
    const auto rising = gpr::optim::weakModeContinuation(
        weakCertificate(direction, 1.0, h, -0.01), centre_gradient, 0.01, 0.05);
    ASSERT_TRUE(rising.valid);
    EXPECT_NEAR(rising.third, 1.0, 1e-12);
    EXPECT_NEAR(rising.direction.dot(direction), 1.0, 1e-12);
    EXPECT_NEAR(rising.length, 0.021, 1e-12);
    // A curvature that falls along +d rises along -d.
    const auto falling = gpr::optim::weakModeContinuation(
        weakCertificate(direction, -1.0, h, -0.01), centre_gradient, 0.01,
        0.05);
    ASSERT_TRUE(falling.valid);
    EXPECT_NEAR(falling.direction.dot(direction), -1.0, 1e-12);
    EXPECT_NEAR(falling.length, 0.021, 1e-12);
    // The displacement is at least one stencil step and at most the
    // dimer's step bound; a curvature that does not change takes the bound.
    EXPECT_NEAR(gpr::optim::weakModeContinuation(
                    weakCertificate(direction, 100.0, h, -0.01),
                    centre_gradient, 0.01, 0.05)
                    .length,
                h, 1e-12);
    EXPECT_NEAR(gpr::optim::weakModeContinuation(
                    weakCertificate(direction, 1e-6, h, -0.01), centre_gradient,
                    0.01, 0.05)
                    .length,
                0.05, 1e-12);
    EXPECT_NEAR(gpr::optim::weakModeContinuation(
                    weakCertificate(direction, 0.0, h, -0.01), centre_gradient,
                    0.01, 0.05)
                    .length,
                0.05, 1e-12);
    // An unresolved bound lifts by the resolution margin alone.
    EXPECT_NEAR(gpr::optim::weakModeContinuation(
                    weakCertificate(direction, 1.0, h,
                                    -std::numeric_limits<double>::infinity()),
                    centre_gradient, 0.01, 0.05)
                    .length,
                h, 1e-12);
    // A certificate without a refined weak mode offers no continuation.
    gpr::optim::StencilIndexCertificate bare;
    EXPECT_FALSE(
        gpr::optim::weakModeContinuation(bare, centre_gradient, 0.01, 0.05)
            .valid);
}

TEST(StencilIndex, ContinuationRespectsABoundSmallerThanTheStencilStep)
{
    gpr::optim::StencilIndexCertificate certificate;
    certificate.weak_step = 0.01;
    certificate.weak_direction = Eigen::VectorXd::Unit(3, 0);
    certificate.positive_lower = -0.01;
    const Eigen::VectorXd gradient = Eigen::VectorXd::Zero(3);
    for (const double third: {-100.0, -0.1, 0.0, 0.1, 100.0}) {
        SCOPED_TRACE(third);
        certificate.weak_even = 0.5 * third * certificate.weak_step *
                                certificate.weak_step *
                                certificate.weak_direction;
        const auto continuation = gpr::optim::weakModeContinuation(
            certificate, gradient, 0.01, 0.005);
        ASSERT_TRUE(continuation.valid);
        EXPECT_DOUBLE_EQ(continuation.length, 0.005);
        EXPECT_DOUBLE_EQ((continuation.length * continuation.direction).norm(),
                         0.005);
        EXPECT_DOUBLE_EQ(continuation.direction(0), third < 0.0 ? -1.0 : 1.0);
    }
}

TEST(StencilIndex, WeakNegativeModeIsContinuedAlongItselfUntilCertified)
{
    constexpr double h = 0.01;
    // The weak mode's curvature is -2e-4 at the origin, inside the
    // resolution 3e-4 the quartic coupling sets, and rises at 0.1 per
    // Angstrom along the mode; the refined block signs it negative beyond
    // its error, so the stencil's verdict is higher order from the weak
    // block, not from the coarse spectrum.
    // A resolved complement keeps its mixing with q1 below the tolerance
    // of the analytic rate 2 c, while the stencil's resolution stays set
    // by the quartic coupling.
    const WeakModeSurface surface(-2.0e-4, 0.0, 12.0, 0.05, 1.0);
    gpr::optim::StencilIndex index;
    const auto first = surface.certify(0.0, h, &index);
    ASSERT_TRUE(index.valid);
    EXPECT_GT(index.curvatures(1), -index.resolution);
    EXPECT_TRUE(first.higher_order);
    EXPECT_TRUE(first.weak_higher_order);
    EXPECT_FALSE(first.first_order);
    EXPECT_LT(first.negative_pair_upper, 0.0);
    // The continuation runs along +q1, where the curvature rises, by the
    // lift the bound needs over the measured rate 2 c.
    const Eigen::VectorXd centre = surface.position(0.0);
    const auto continuation = gpr::optim::weakModeContinuation(
        first, surface.gradient(centre), index.resolution, 0.05);
    ASSERT_TRUE(continuation.valid);
    EXPECT_NEAR(continuation.third, 0.1, 1e-6);
    EXPECT_GT(continuation.direction.dot(surface.vibrational.col(1)), 0.9);
    EXPECT_GE(continuation.length, h);
    EXPECT_LE(continuation.length, 0.05);
    // At the continued point the weak mode is certified positive.
    const auto second = surface.certifyAt(
        centre + continuation.length * continuation.direction, h);
    EXPECT_TRUE(second.first_order);
    EXPECT_FALSE(second.higher_order);
    EXPECT_GT(second.positive_lower, 0.0);
    // A second negative mode the coarse stencil resolves is not weak.
    const WeakModeSurface clear(-0.05, 0.0, 12.0);
    const auto refused = clear.certify(0.0, h);
    EXPECT_TRUE(refused.higher_order);
    EXPECT_FALSE(refused.weak_higher_order);
}

TEST(StencilIndex, ContinuationLiftsCurvatureWithUnequalMassesAndMassRescaling)
{
    constexpr double h = 1.0e-3;
    constexpr double slope = 1.0;
    constexpr double resolution = 0.02;
    const WeakModeSurface geometry(0.0, 0.0, 0.0);
    Eigen::Vector4d masses;
    masses << 1.0, 12.0, 16.0, 14.0;
    const Eigen::MatrixXd rigid =
        gpr::optim::massWeightedRigidMotions(geometry.reference, masses);
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(rigid, Eigen::ComputeFullU);
    const Eigen::MatrixXd modes = svd.matrixU().rightCols(6);
    Eigen::VectorXd root(12);
    for (Eigen::Index i = 0; i < root.size(); ++i)
        root(i) = std::sqrt(masses(i / 3));
    Eigen::VectorXd curvatures(6);
    curvatures << -1.0, -0.01, 1.0, 2.0, 3.0, 4.0;
    const Eigen::MatrixXd hessian = root.asDiagonal() * modes *
                                    curvatures.asDiagonal() *
                                    modes.transpose() * root.asDiagonal();
    const Eigen::VectorXd direction =
        modes.col(1).cwiseQuotient(root).normalized();
    const auto gradient = [&](const Eigen::VectorXd& x) -> Eigen::VectorXd {
        const Eigen::VectorXd displacement = x - geometry.reference;
        const double q = direction.dot(displacement);
        return hessian * displacement + 0.5 * slope * q * q * direction;
    };
    const auto gradients = [&](const Eigen::MatrixXd& points) {
        Eigen::MatrixXd rows(points.cols(), points.rows());
        for (Eigen::Index i = 0; i < points.cols(); ++i)
            rows.row(i) = gradient(points.col(i)).transpose();
        return rows;
    };
    double unit_scale_length = 0.0;
    for (const double mass_scale: {1.0, 12.0, 100.0}) {
        SCOPED_TRACE(mass_scale);
        const Eigen::VectorXd scaled_masses = mass_scale * masses;
        auto index = gpr::optim::analyzeStencilIndex(
            hessian, geometry.reference, scaled_masses);
        ASSERT_TRUE(index.valid);
        // The supplied error envelope places the second eigenvalue in
        // the weak band. It scales with the mass-weighted Hessian.
        index.resolution = resolution / mass_scale;
        const auto certificate = gpr::optim::certifyStencilIndex(
            index, geometry.reference, scaled_masses, h, gradients);
        ASSERT_TRUE(certificate.weak_higher_order);
        const auto continuation = gpr::optim::weakModeContinuation(
            certificate, gradient(geometry.reference), index.resolution, 1.0);
        ASSERT_TRUE(continuation.valid);
        ASSERT_GT(continuation.length, h);
        ASSERT_LT(continuation.length, 1.0);
        EXPECT_NEAR(continuation.direction.dot(direction), 1.0, 1.0e-10);
        // The analytic Cartesian Hessian changes by slope*q*d*d^T.
        // Its mass-weighted Rayleigh quotient must gain the requested
        // lift, independent of the uniform choice of mass scale.
        const Eigen::VectorXd moved =
            geometry.reference + continuation.length * continuation.direction;
        const double q = direction.dot(moved - geometry.reference);
        const Eigen::MatrixXd moved_hessian =
            hessian + slope * q * direction * direction.transpose();
        const Eigen::VectorXd cartesian_mode =
            index.modes.col(1).cwiseQuotient(std::sqrt(mass_scale) * root);
        const double initial = cartesian_mode.dot(hessian * cartesian_mode);
        const double lifted =
            cartesian_mode.dot(moved_hessian * cartesian_mode);
        const double expected_lift =
            2.0 * std::max(-certificate.positive_lower, 0.0) +
            0.1 * index.resolution;
        EXPECT_NEAR(mass_scale * (lifted - initial), mass_scale * expected_lift,
                    1.0e-9);
        if (mass_scale == 1.0)
            unit_scale_length = continuation.length;
        else
            EXPECT_NEAR(continuation.length, unit_scale_length, 1.0e-8);
    }
}

TEST(StencilIndex, ContinuationsAreBounded)
{
    int continuations = 0;
    using gpr::optim::StencilAction;
    EXPECT_EQ(
        gpr::optim::nextStencilAction(false, false, false, continuations, 3),
        StencilAction::Accept);
    EXPECT_EQ(continuations, 0);
    // A second negative mode of the coarse stencil is left at once.
    EXPECT_EQ(
        gpr::optim::nextStencilAction(true, false, true, continuations, 3),
        StencilAction::LeaveHigherOrder);
    EXPECT_EQ(continuations, 0);
    for (int round = 1; round <= 3; ++round) {
        EXPECT_EQ(
            gpr::optim::nextStencilAction(false, false, true, continuations, 3),
            StencilAction::ContinueUncertified);
        EXPECT_EQ(continuations, round);
    }
    // A mode that stays uncertified ends at the bound with its verdict.
    EXPECT_EQ(
        gpr::optim::nextStencilAction(false, false, true, continuations, 3),
        StencilAction::AcceptUncertified);
    EXPECT_EQ(continuations, 3);
    int none = 0;
    EXPECT_EQ(gpr::optim::nextStencilAction(false, false, true, none, 0),
              StencilAction::AcceptUncertified);
    // A weak second negative mode is left at once while the restarts
    // allow, without spending continuations, and returned when they do not.
    int weak = 0;
    EXPECT_EQ(gpr::optim::nextStencilAction(true, true, false, weak, 1),
              StencilAction::LeaveHigherOrder);
    EXPECT_EQ(weak, 0);
    EXPECT_EQ(gpr::optim::nextStencilAction(false, true, false, weak, 1),
              StencilAction::AcceptUncertified);
    EXPECT_EQ(weak, 0);
}

TEST(StencilIndexTest, PairRitzProbeProvesASecondNegativeMode)
{
    // Two atoms, six coordinates, unit masses: a Hessian with curvatures
    // -1, -0.01 and four positive ones. The probe on the two negative
    // eigenvectors returns both curvatures; on the first and a positive
    // eigenvector its larger Ritz curvature is positive.
    Eigen::MatrixXd basis =
        Eigen::HouseholderQR<Eigen::MatrixXd>(Eigen::MatrixXd::Random(6, 6))
            .householderQ();
    Eigen::VectorXd curvatures(6);
    curvatures << -1.0, -0.01, 0.5, 1.0, 2.0, 3.0;
    const Eigen::MatrixXd hessian =
        basis * curvatures.asDiagonal() * basis.transpose();
    const Eigen::VectorXd center = Eigen::VectorXd::Constant(6, 0.3);
    const Eigen::VectorXd masses = Eigen::VectorXd::Ones(2);
    int calls = 0;
    const auto gradients = [&](const Eigen::MatrixXd& points) {
        calls += static_cast<int>(points.cols());
        return Eigen::MatrixXd(
            ((hessian * (points.colwise() - center)).transpose()));
    };
    const auto negative = gpr::optim::probePairRitz(
        center, masses, basis.col(0), basis.col(1), 1e-3, gradients);
    ASSERT_TRUE(negative.measured);
    EXPECT_EQ(calls, 4);
    EXPECT_NEAR(negative.lower, -1.0, 1e-9);
    EXPECT_NEAR(negative.upper, -0.01, 1e-9);
    EXPECT_LT(negative.asymmetry, 1e-9);
    const auto mixed = gpr::optim::probePairRitz(center, masses, basis.col(0),
                                                 basis.col(2), 1e-3, gradients);
    ASSERT_TRUE(mixed.measured);
    EXPECT_GT(mixed.upper, 0.0);
}

TEST(StencilIndexTest, PairRitzProbeIsAnUpperBoundOnTheSecondCurvature)
{
    // Courant--Fischer: on any pair the larger Ritz curvature bounds the
    // second-smallest curvature from above, here with unequal masses.
    Eigen::MatrixXd basis =
        Eigen::HouseholderQR<Eigen::MatrixXd>(Eigen::MatrixXd::Random(6, 6))
            .householderQ();
    Eigen::VectorXd curvatures(6);
    curvatures << -2.0, -0.3, 0.1, 0.7, 1.5, 4.0;
    Eigen::VectorXd masses(2);
    masses << 1.0, 12.0;
    Eigen::VectorXd root(6);
    for (Eigen::Index k = 0; k < 6; ++k)
        root(k) = std::sqrt(masses(k / 3));
    // Cartesian Hessian whose mass-weighted form has these curvatures.
    const Eigen::MatrixXd mass_weighted =
        basis * curvatures.asDiagonal() * basis.transpose();
    const Eigen::MatrixXd hessian =
        root.asDiagonal() * mass_weighted * root.asDiagonal();
    const Eigen::VectorXd center = Eigen::VectorXd::Zero(6);
    const auto gradients = [&](const Eigen::MatrixXd& points) {
        return Eigen::MatrixXd((hessian * points).transpose());
    };
    for (int trial = 0; trial < 20; ++trial) {
        const Eigen::VectorXd u = Eigen::VectorXd::Random(6);
        const Eigen::VectorXd v = Eigen::VectorXd::Random(6);
        const auto probe =
            gpr::optim::probePairRitz(center, masses, u, v, 1e-3, gradients);
        ASSERT_TRUE(probe.measured);
        EXPECT_GE(probe.upper, -0.3 - 1e-9);
        EXPECT_GE(probe.lower, -2.0 - 1e-9);
    }
}

TEST(StencilIndexTest, SubspaceRitzProbeBoundsTheOrderedCurvatures)
{
    // Courant--Fischer on a larger span: the i-th Ritz curvature bounds the
    // i-th curvature from above, two calls per retained direction, and the
    // eigen-directions themselves reproduce the curvatures.
    Eigen::MatrixXd basis =
        Eigen::HouseholderQR<Eigen::MatrixXd>(Eigen::MatrixXd::Random(6, 6))
            .householderQ();
    Eigen::VectorXd curvatures(6);
    curvatures << -2.0, -0.3, 0.1, 0.7, 1.5, 4.0;
    Eigen::VectorXd masses(2);
    masses << 1.0, 12.0;
    Eigen::VectorXd root(6);
    for (Eigen::Index k = 0; k < 6; ++k)
        root(k) = std::sqrt(masses(k / 3));
    const Eigen::MatrixXd mass_weighted =
        basis * curvatures.asDiagonal() * basis.transpose();
    const Eigen::MatrixXd hessian =
        root.asDiagonal() * mass_weighted * root.asDiagonal();
    const Eigen::VectorXd center = Eigen::VectorXd::Random(6);
    int calls = 0;
    const auto gradients = [&](const Eigen::MatrixXd& points) {
        calls += static_cast<int>(points.cols());
        return Eigen::MatrixXd(
            ((hessian * (points.colwise() - center)).transpose()));
    };
    for (int trial = 0; trial < 20; ++trial) {
        const Eigen::MatrixXd candidates = Eigen::MatrixXd::Random(6, 3);
        calls = 0;
        const auto probe = gpr::optim::probeSubspaceRitz(
            center, masses, candidates, 1e-3, gradients);
        ASSERT_TRUE(probe.measured);
        ASSERT_EQ(probe.values.size(), 3);
        EXPECT_EQ(calls, 6);
        for (Eigen::Index i = 0; i < 3; ++i)
            EXPECT_GE(probe.values(i), curvatures(i) - 1e-9);
        EXPECT_LT(probe.asymmetry, 1e-9);
    }
    // The two lowest eigen-directions as Cartesian directions, and a
    // multiple of the first, which the orthonormalization drops.
    Eigen::MatrixXd exact(6, 3);
    exact.col(0) = basis.col(0).cwiseQuotient(root);
    exact.col(1) = basis.col(1).cwiseQuotient(root);
    exact.col(2) = 2.0 * exact.col(0);
    calls = 0;
    const auto probe =
        gpr::optim::probeSubspaceRitz(center, masses, exact, 1e-3, gradients);
    ASSERT_TRUE(probe.measured);
    ASSERT_EQ(probe.values.size(), 2);
    EXPECT_EQ(calls, 4);
    EXPECT_NEAR(probe.values(0), -2.0, 1e-9);
    EXPECT_NEAR(probe.values(1), -0.3, 1e-9);
    EXPECT_NEAR(std::abs(probe.directions.col(1).normalized().dot(
                    exact.col(1).normalized())),
                1.0, 1e-9);
}

TEST(FragmentRotations, AcyclicBondTurnsItsSmallerSideAndRingsTurnNothing)
{
    // Ethane-like: the carbon bond turns one methyl group; a C-H bond has a
    // single atom on its axis and turns nothing.
    Eigen::VectorXd ethane(24);
    ethane << 0.0, 0.0, 0.0, 1.54, 0.0, 0.0,                  //
        -0.5, 1.0, 0.0, -0.5, -0.5, 0.87, -0.5, -0.5, -0.87,  //
        2.04, 1.0, 0.0, 2.04, -0.5, 0.87, 2.04, -0.5, -0.87;
    const std::vector<std::pair<int, int>> bonds{{0, 1}, {0, 2}, {0, 3}, {0, 4},
                                                 {1, 5}, {1, 6}, {1, 7}};
    const auto rotations =
        gpr::optim::fragmentRotationDirections(ethane, bonds);
    ASSERT_EQ(rotations.directions.cols(), 1);
    ASSERT_EQ(rotations.bonds.size(), 1u);
    EXPECT_EQ(rotations.bonds[0].first, 0);
    EXPECT_EQ(rotations.bonds[0].second, 1);
    const Eigen::VectorXd d = rotations.directions.col(0);
    EXPECT_NEAR(d.norm(), 1.0, 1e-12);
    const Eigen::Vector3d axis(1.0, 0.0, 0.0);
    for (int i = 0; i < 8; ++i) {
        const Eigen::Vector3d move = d.segment<3>(3 * i);
        EXPECT_NEAR(move.dot(axis), 0.0, 1e-12) << "atom " << i;
        if (i == 0 || i == 1 || i >= 5)
            EXPECT_NEAR(move.norm(), 0.0, 1e-12) << "atom " << i;
        else
            EXPECT_GT(move.norm(), 0.1) << "atom " << i;
    }
    // Three carbons in a ring: every bond lies on the ring.
    Eigen::VectorXd ring(9);
    ring << 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.75, 1.3, 0.0;
    const auto none =
        gpr::optim::fragmentRotationDirections(ring, {{0, 1}, {1, 2}, {2, 0}});
    EXPECT_EQ(none.directions.cols(), 0);
}

namespace {

gpr::Coord physicalBasisGeometry()
{
    gpr::Coord positions(1, 12);
    positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0;
    return positions;
}

Eigen::MatrixXd weightedSymmetryDirections(const gpr::Coord& positions,
                                           const Eigen::VectorXd& masses)
{
    Eigen::Vector3d centre = Eigen::Vector3d::Zero();
    for (Eigen::Index atom = 0; atom < masses.size(); ++atom)
        centre +=
            masses(atom) * positions.row(0).segment<3>(3 * atom).transpose();
    centre /= masses.sum();
    Eigen::MatrixXd directions = Eigen::MatrixXd::Zero(positions.cols(), 6);
    for (Eigen::Index atom = 0; atom < masses.size(); ++atom) {
        const Eigen::Vector3d position =
            positions.row(0).segment<3>(3 * atom).transpose() - centre;
        const double root = std::sqrt(masses(atom));
        for (Eigen::Index axis = 0; axis < 3; ++axis) {
            directions(3 * atom + axis, axis) = root;
            directions.block<3, 1>(3 * atom, 3 + axis) =
                root * Eigen::Vector3d::Unit(axis).cross(position);
        }
    }
    return directions;
}

void expectOrthonormal(const Eigen::MatrixXd& basis)
{
    EXPECT_LT((basis.transpose() * basis -
               Eigen::MatrixXd::Identity(basis.cols(), basis.cols()))
                  .norm(),
              1e-12);
}

}  // namespace

TEST(PhysicalCurvatureBasis, MovingMassesFollowTheFullFrameMobilityOrder)
{
    gpr::AtomsConfiguration config;
    config.is_frozen.resize(1, 5);
    config.is_frozen << FROZEN_ATOM, MOVING_ATOM, FROZEN_ATOM, MOVING_ATOM,
        MOVING_ATOM;
    config.atomic_masses.resize(5);
    config.atomic_masses << 31.0, 2.0, 127.0, 12.0, 16.0;
    const Eigen::VectorXd masses = gpr::optim::movingAtomicMasses(config, 3);
    ASSERT_EQ(masses.size(), 3);
    EXPECT_DOUBLE_EQ(masses(0), 2.0);
    EXPECT_DOUBLE_EQ(masses(1), 12.0);
    EXPECT_DOUBLE_EQ(masses(2), 16.0);
    config.atomic_masses.resize(0);
    EXPECT_EQ(gpr::optim::movingAtomicMasses(config, 3),
              Eigen::Vector3d::Ones());
    config.is_frozen.resize(0, 0);
    config.atomic_masses = masses;
    EXPECT_EQ(gpr::optim::movingAtomicMasses(config, 3), masses);
}

TEST(PhysicalCurvatureBasis, RejectsInconsistentMasksAndInvalidInputMasses)
{
    gpr::AtomsConfiguration config;
    config.is_frozen.resize(1, 3);
    config.is_frozen << MOVING_ATOM, FROZEN_ATOM, MOVING_ATOM;
    config.atomic_masses = Eigen::Vector3d(2.0, 12.0, 16.0);
    EXPECT_THROW(gpr::optim::movingAtomicMasses(config, 3),
                 std::invalid_argument);
    EXPECT_THROW(gpr::optim::movingAtomicMasses(config, -1),
                 std::invalid_argument);
    for (const double mass: {0.0, -1.0, std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()}) {
        config.atomic_masses(1) = mass;
        EXPECT_THROW(gpr::optim::movingAtomicMasses(config, 2),
                     std::invalid_argument);
    }
    config.atomic_masses = Eigen::Vector3d::Ones();
    config.is_frozen(0, 1) = 2;
    EXPECT_THROW(gpr::optim::movingAtomicMasses(config, 2),
                 std::invalid_argument);
    config.is_frozen(0, 1) = FROZEN_ATOM;
    config.atomic_masses = Eigen::Vector2d::Ones();
    EXPECT_THROW(gpr::optim::movingAtomicMasses(config, 2),
                 std::invalid_argument);
    config.is_frozen.resize(0, 0);
    EXPECT_THROW(gpr::optim::movingAtomicMasses(config, 3),
                 std::invalid_argument);
    config.is_frozen.resize(2, 2);
    config.is_frozen.setConstant(MOVING_ATOM);
    config.atomic_masses = Eigen::Vector4d::Ones();
    EXPECT_THROW(gpr::optim::movingAtomicMasses(config, 4),
                 std::invalid_argument);
}

TEST(PhysicalCurvatureBasis, UnequalMassDirectionsExcludePhysicalRigidMotion)
{
    const gpr::Coord positions = physicalBasisGeometry();
    gpr::AtomsConfiguration config;
    config.atomic_masses = Eigen::Vector4d(1.0, 2.0, 12.0, 16.0);
    const Eigen::MatrixXd basis =
        gpr::optim::massWeightedPhysicalCurvatureBasis(positions, config);
    ASSERT_EQ(basis.rows(), 12);
    ASSERT_EQ(basis.cols(), 6);
    expectOrthonormal(basis);
    const Eigen::MatrixXd rigid =
        weightedSymmetryDirections(positions, config.atomic_masses);
    EXPECT_LT((basis.transpose() * rigid).norm(), 1e-11);
}

TEST(PhysicalCurvatureBasis, PeriodicCellsRetainRotationsAndExcludeTranslations)
{
    const gpr::Coord positions = physicalBasisGeometry();
    gpr::AtomsConfiguration config;
    config.atomic_masses = Eigen::Vector4d(1.0, 2.0, 12.0, 16.0);
    config.cell[0] = 10.0;
    config.cell[4] = 11.0;
    config.cell[8] = 12.0;
    const Eigen::MatrixXd basis =
        gpr::optim::massWeightedPhysicalCurvatureBasis(positions, config);
    ASSERT_EQ(basis.cols(), 9);
    expectOrthonormal(basis);
    const Eigen::MatrixXd rigid =
        weightedSymmetryDirections(positions, config.atomic_masses);
    EXPECT_LT((basis.transpose() * rigid.leftCols(3)).norm(), 1e-12);
    EXPECT_LT(
        (basis * (basis.transpose() * rigid.rightCols(3)) - rigid.rightCols(3))
            .norm(),
        1e-11);
    std::fill_n(config.cell, 9, 0.0);
    const Eigen::MatrixXd translations_only =
        gpr::optim::massWeightedPhysicalCurvatureBasis(positions, config,
                                                       false);
    EXPECT_LT((basis * basis.transpose() -
               translations_only * translations_only.transpose())
                  .norm(),
              1e-12);
}

TEST(PhysicalCurvatureBasis, FrozenAnchorsRetainEveryPackedMovingDirection)
{
    gpr::AtomsConfiguration config;
    config.is_frozen.resize(1, 5);
    config.is_frozen << FROZEN_ATOM, MOVING_ATOM, FROZEN_ATOM, MOVING_ATOM,
        MOVING_ATOM;
    config.atomic_masses.resize(5);
    config.atomic_masses << 31.0, 2.0, 127.0, 12.0, 16.0;
    const gpr::Coord moving = physicalBasisGeometry().leftCols(9);
    const Eigen::MatrixXd basis =
        gpr::optim::massWeightedPhysicalCurvatureBasis(moving, config);
    EXPECT_EQ(basis, Eigen::MatrixXd::Identity(9, 9));
    for (bool active: {false, true}) {
        gpr::AtomsConfiguration anchored;
        anchored.atomic_masses = Eigen::Vector3d(2.0, 12.0, 16.0);
        auto& frozen =
            active ? anchored.atoms_froz_active : anchored.atoms_froz_inactive;
        frozen.positions = gpr::Coord::Zero(1, 3);
        EXPECT_EQ(
            gpr::optim::massWeightedPhysicalCurvatureBasis(moving, anchored),
            Eigen::MatrixXd::Identity(9, 9));
    }
}

TEST(PhysicalCurvatureBasis, PhysicalSpacePreservesCoordinateAndMassUnits)
{
    const gpr::Coord positions = physicalBasisGeometry();
    gpr::AtomsConfiguration config;
    const Eigen::Vector4d masses(1.0, 2.0, 12.0, 16.0);
    config.atomic_masses = masses;
    const Eigen::MatrixXd baseline =
        gpr::optim::massWeightedPhysicalCurvatureBasis(positions, config);
    const Eigen::MatrixXd projector = baseline * baseline.transpose();
    for (const double coordinate_scale: {1e-10, 1.0, 1e10}) {
        for (const double mass_scale: {0.01, 1.0, 100.0}) {
            config.atomic_masses = mass_scale * masses;
            const gpr::Coord scaled = coordinate_scale * positions;
            const Eigen::MatrixXd basis =
                gpr::optim::massWeightedPhysicalCurvatureBasis(scaled, config);
            ASSERT_EQ(basis.cols(), 6);
            expectOrthonormal(basis);
            EXPECT_LT((basis * basis.transpose() - projector).norm(), 1e-11);
        }
    }
}

TEST(PhysicalCurvatureBasis,
     LinearDiatomicRetainsItsStretchForUnitAndUnequalMasses)
{
    gpr::Coord positions(1, 6);
    positions << -1.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    for (bool unit: {false, true}) {
        gpr::AtomsConfiguration config;
        if (!unit) config.atomic_masses = Eigen::Vector2d(2.0, 12.0);
        const Eigen::VectorXd masses =
            gpr::optim::movingAtomicMasses(config, 2);
        const Eigen::MatrixXd basis =
            gpr::optim::massWeightedPhysicalCurvatureBasis(positions, config);
        ASSERT_EQ(basis.cols(), 1);
        expectOrthonormal(basis);
        Eigen::VectorXd stretch = Eigen::VectorXd::Zero(6);
        stretch(0) = std::sqrt(masses(1));
        stretch(3) = -std::sqrt(masses(0));
        stretch.normalize();
        EXPECT_NEAR(std::abs(stretch.dot(basis.col(0))), 1.0, 1e-12);
    }
}

TEST(PhysicalCurvatureBasis, EmptyAndSingleAtomSpacesHaveExplicitDimensions)
{
    gpr::AtomsConfiguration config;
    const Eigen::MatrixXd empty =
        gpr::optim::massWeightedPhysicalCurvatureBasis(gpr::Coord(0, 0),
                                                       config);
    EXPECT_EQ(empty.rows(), 0);
    EXPECT_EQ(empty.cols(), 0);
    const Eigen::MatrixXd isolated =
        gpr::optim::massWeightedPhysicalCurvatureBasis(gpr::Coord::Zero(1, 3),
                                                       config);
    EXPECT_EQ(isolated.rows(), 3);
    EXPECT_EQ(isolated.cols(), 0);
    EXPECT_THROW(gpr::optim::massWeightedPhysicalCurvatureBasis(
                     gpr::Coord::Zero(2, 3), config),
                 std::invalid_argument);
    EXPECT_THROW(gpr::optim::massWeightedPhysicalCurvatureBasis(
                     gpr::Coord::Zero(1, 4), config),
                 std::invalid_argument);
    gpr::Coord invalid = gpr::Coord::Zero(1, 3);
    invalid(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(
        gpr::optim::massWeightedPhysicalCurvatureBasis(invalid, config),
        std::invalid_argument);
}

namespace {

/// The plan of a search that asked for the index certificate.
gpr::optim::ForceStopStencilPlan requestedPlan(
    gpr::optim::SaddleSearchFamily family =
        gpr::optim::SaddleSearchFamily::Dimer)
{
    return gpr::optim::planForceStopStencil(family, /*requested=*/true);
}

gpr::optim::ForceStopCertificateResult certificateFor(
    gpr::optim::SaddleSearchFamily family, bool first_order_on_first,
    bool higher_order)
{
    // The family selects the same plan. A per-method plan would fail below.
    const auto plan = requestedPlan(family);
    EXPECT_TRUE(plan.measure_stencil);
    EXPECT_FALSE(plan.resume_force_loop);
    EXPECT_TRUE(plan.refine_soft_modes);
    EXPECT_FALSE(gpr::optim::forceStopStencilCertifies(false, false));
    EXPECT_TRUE(gpr::optim::forceStopStencilCertifies(true, true));
    int measures = 0;
    int refines = 0;
    const auto outcome = gpr::optim::runForceStopCertificate(
        [&]() {
            gpr::optim::ForceStopMeasurement measured;
            measured.measured = true;
            measured.calls = 4;
            // 0fa3c694 left this measurement out and exited uncertified.
            // 1105790c resumed the force loop after a higher-order reading.
            if (measures == 0 && !first_order_on_first) {
                measured.first_order = false;
                measured.higher_order = higher_order;
            } else {
                measured.first_order = true;
                measured.higher_order = false;
            }
            ++measures;
            return measured;
        },
        [&]() {
            ++refines;
            return 1;
        },
        plan);
    EXPECT_FALSE(outcome.resume_force_loop);
    EXPECT_EQ(plan.resume_force_loop, outcome.resume_force_loop);
    if (first_order_on_first) {
        EXPECT_TRUE(outcome.certified);
        EXPECT_EQ(measures, 1);
        EXPECT_EQ(refines, 0);
    } else if (higher_order) {
        EXPECT_TRUE(outcome.certified);
        EXPECT_EQ(measures, 2);
        EXPECT_EQ(refines, 1);
    } else {
        EXPECT_FALSE(outcome.certified);
        EXPECT_EQ(refines, 0);
    }
    return outcome;
}

}  // namespace

// 0fa3c694 stopped on the force and returned with the stencil unmeasured.
// 1105790c kept the force loop going after a higher-order reading.
TEST(ForceStopStencil, PersistentHigherOrderRequestsMinModeEscape)
{
    int measures = 0;
    int refines = 0;
    const auto outcome = gpr::optim::runForceStopCertificate(
        [&]() {
            gpr::optim::ForceStopMeasurement measured;
            measured.measured = true;
            measured.calls = 3;
            measured.first_order = false;
            measured.higher_order = true;
            ++measures;
            return measured;
        },
        [&]() {
            ++refines;
            return 2;
        },
        requestedPlan());
    EXPECT_FALSE(outcome.certified);
    EXPECT_TRUE(outcome.needs_min_mode_escape);
    EXPECT_TRUE(outcome.higher_order);
    EXPECT_EQ(refines, gpr::optim::forceStopSoftRefinementLimit());
    EXPECT_EQ(measures, gpr::optim::forceStopSoftRefinementLimit() + 1);
    for (const auto family: {gpr::optim::SaddleSearchFamily::Dimer,
                             gpr::optim::SaddleSearchFamily::MinMode,
                             gpr::optim::SaddleSearchFamily::Neb,
                             gpr::optim::SaddleSearchFamily::OciNeb}) {
        const auto plan = requestedPlan(family);
        EXPECT_TRUE(plan.measure_stencil);
        EXPECT_FALSE(plan.resume_force_loop);
        EXPECT_TRUE(plan.refine_soft_modes);
    }
}

// The certificate is spent on request only. A search that was not asked
// returns at the force stop: no stencil, no soft-mode walk, no hand-off,
// whichever family it is and whatever a later stage would own.
TEST(ForceStopStencil, UnrequestedCertificateMeasuresNothing)
{
    for (const auto family: {gpr::optim::SaddleSearchFamily::Dimer,
                             gpr::optim::SaddleSearchFamily::MinMode,
                             gpr::optim::SaddleSearchFamily::Neb,
                             gpr::optim::SaddleSearchFamily::OciNeb}) {
        for (const bool following: {false, true}) {
            for (const bool held: {false, true}) {
                gpr::optim::ForceStopStencilQuery query;
                query.family = family;
                query.following_stage_owns_certificate = following;
                query.columns_already_measured = held;
                EXPECT_FALSE(query.requested);
                const auto plan = gpr::optim::planForceStopStencil(query);
                EXPECT_FALSE(plan.measure_stencil);
                EXPECT_FALSE(plan.refine_soft_modes);
                EXPECT_FALSE(plan.defer_certificate);
                EXPECT_FALSE(plan.reuse_columns);
                EXPECT_FALSE(plan.hand_off);
                EXPECT_FALSE(plan.resume_force_loop);
                EXPECT_FALSE(gpr::optim::forceStopCertificatePlanned(plan));
                int measures = 0;
                int refines = 0;
                const auto outcome = gpr::optim::runForceStopCertificate(
                    [&]() {
                        ++measures;
                        return gpr::optim::ForceStopMeasurement{};
                    },
                    [&]() {
                        ++refines;
                        return 1;
                    },
                    plan);
                EXPECT_EQ(measures, 0);
                EXPECT_EQ(refines, 0);
                EXPECT_EQ(outcome.calls, 0);
                EXPECT_EQ(outcome.measurements, 0);
                EXPECT_FALSE(outcome.measured);
                EXPECT_FALSE(outcome.certified);
                EXPECT_FALSE(outcome.hand_off);
                EXPECT_FALSE(outcome.deferred_to_following_stage);
                EXPECT_FALSE(outcome.needs_min_mode_escape);
            }
        }
    }
    const auto unasked = gpr::optim::planForceStopStencil(
        gpr::optim::SaddleSearchFamily::Dimer, /*requested=*/false);
    EXPECT_FALSE(gpr::optim::forceStopCertificatePlanned(unasked));
    EXPECT_TRUE(gpr::optim::forceStopCertificatePlanned(requestedPlan()));
}

TEST(ForceStopStencil, IndexOneRefinementCertifiesWithoutAnotherStencil)
{
    int measures = 0;
    const auto outcome = gpr::optim::runForceStopCertificate(
        [&]() {
            gpr::optim::ForceStopMeasurement measured;
            measured.measured = true;
            measured.calls = 5;
            measured.first_order = false;
            measured.higher_order = true;
            ++measures;
            return measured;
        },
        [&]() { return gpr::optim::forceStopRefinementCertified(); },
        requestedPlan());
    EXPECT_TRUE(outcome.certified);
    EXPECT_TRUE(outcome.first_order);
    EXPECT_FALSE(outcome.higher_order);
    EXPECT_FALSE(outcome.needs_min_mode_escape);
    EXPECT_EQ(measures, 1);
    EXPECT_EQ(outcome.soft_refinements, 1);
}

// A later soft-mode walk that is still higher-order must not buy another
// full stencil. Develop measured again because every positive refine
// return asked for one.
TEST(ForceStopStencil, StillHigherRefinementSkipsTheFullStencil)
{
    int measures = 0;
    const auto outcome = gpr::optim::runForceStopCertificate(
        [&]() {
            gpr::optim::ForceStopMeasurement measured;
            measured.measured = true;
            measured.calls = 163;
            measured.first_order = false;
            measured.higher_order = true;
            ++measures;
            return measured;
        },
        [&]() { return gpr::optim::forceStopRefinementStillHigher(); },
        requestedPlan());
    EXPECT_FALSE(outcome.certified);
    EXPECT_TRUE(outcome.needs_min_mode_escape);
    EXPECT_TRUE(outcome.higher_order);
    EXPECT_EQ(measures, 1);
    EXPECT_EQ(outcome.measurements, 1);
    EXPECT_EQ(outcome.soft_refinements,
              gpr::optim::forceStopSoftRefinementLimit());
    EXPECT_EQ(outcome.calls, 163);
}

TEST(ForceStopStencil, SoftModeBlockRefusesWithoutAFullStencil)
{
    Eigen::VectorXd positions = Eigen::VectorXd::Zero(9);
    positions(3) = 1.0;
    positions(7) = 1.0;
    const Eigen::VectorXd masses = Eigen::VectorXd::Ones(3);
    Eigen::MatrixXd modes(9, 2);
    modes.col(0) = Eigen::VectorXd::Unit(9, 0);
    modes.col(1) = Eigen::VectorXd::Unit(9, 1);
    const auto curvature = [](double second) {
        Eigen::MatrixXd hessian = Eigen::MatrixXd::Identity(9, 9);
        hessian(0, 0) = -2.0;
        hessian(1, 1) = second;
        return hessian;
    };
    const auto probe = [&](double second) {
        int calls = 0;
        const Eigen::MatrixXd hessian = curvature(second);
        const auto gradients = [&](const Eigen::MatrixXd& points) {
            calls += static_cast<int>(points.cols());
            Eigen::MatrixXd samples(points.cols(), points.rows());
            for (Eigen::Index column = 0; column < points.cols(); ++column)
                samples.row(column) =
                    (hessian * points.col(column)).transpose();
            return samples;
        };
        const auto refusal = gpr::optim::refuseSecondNegativeMode(
            positions, masses, modes, 0.01, gradients);
        return std::pair<gpr::optim::SoftModeRefusal, int>{refusal, calls};
    };
    const auto higher = probe(-1.0);
    EXPECT_TRUE(higher.first.higher_order);
    EXPECT_EQ(higher.second, 8);
    EXPECT_LT(higher.first.second, 0.0);
    const auto index_one = probe(1.0);
    EXPECT_FALSE(index_one.first.higher_order);
    EXPECT_EQ(index_one.second, 8);
    EXPECT_GT(index_one.first.second, 0.0);
    Eigen::VectorXd moved = positions;
    moved(0) += 0.05;
    EXPECT_FALSE(gpr::optim::sameStencilGeometry(positions, moved));
    EXPECT_TRUE(gpr::optim::sameStencilGeometry(positions, positions));
}

TEST(ForceStopStencil, DimerCertifiesOnRequest)
{
    const auto outcome = certificateFor(gpr::optim::SaddleSearchFamily::Dimer,
                                        /*first_order_on_first=*/false,
                                        /*higher_order=*/true);
    EXPECT_TRUE(outcome.certified);
    EXPECT_EQ(outcome.soft_refinements, 1);
    EXPECT_FALSE(
        certificateFor(gpr::optim::SaddleSearchFamily::Dimer, false, false)
            .certified);
}

TEST(ForceStopStencil, MinModeCertifiesOnRequest)
{
    const auto outcome =
        certificateFor(gpr::optim::SaddleSearchFamily::MinMode, true, false);
    EXPECT_TRUE(outcome.certified);
    EXPECT_EQ(outcome.measurements, 1);
    EXPECT_EQ(outcome.soft_refinements, 0);
}

TEST(ForceStopStencil, NebCertifiesOnRequest)
{
    const auto outcome =
        certificateFor(gpr::optim::SaddleSearchFamily::Neb, false, true);
    EXPECT_TRUE(outcome.certified);
    EXPECT_FALSE(outcome.resume_force_loop);
}

TEST(ForceStopStencil, FollowingStageSkipsTheStencil)
{
    for (const auto family: {gpr::optim::SaddleSearchFamily::Dimer,
                             gpr::optim::SaddleSearchFamily::MinMode,
                             gpr::optim::SaddleSearchFamily::Neb,
                             gpr::optim::SaddleSearchFamily::OciNeb}) {
        gpr::optim::ForceStopStencilQuery query;
        query.family = family;
        query.requested = true;
        query.following_stage_owns_certificate = true;
        const auto plan = gpr::optim::planForceStopStencil(query);
        EXPECT_FALSE(plan.measure_stencil);
        EXPECT_TRUE(plan.defer_certificate);
        EXPECT_TRUE(plan.hand_off);
        EXPECT_FALSE(plan.refine_soft_modes);
        EXPECT_FALSE(plan.resume_force_loop);
        int measures = 0;
        const auto outcome = gpr::optim::runForceStopCertificate(
            [&]() {
                ++measures;
                return gpr::optim::ForceStopMeasurement{};
            },
            [&]() { return 1; }, plan);
        EXPECT_EQ(measures, 0);
        EXPECT_EQ(outcome.calls, 0);
        EXPECT_TRUE(outcome.deferred_to_following_stage);
        EXPECT_TRUE(outcome.hand_off);
        EXPECT_FALSE(outcome.certified);
        EXPECT_FALSE(outcome.needs_min_mode_escape);
    }
}

TEST(ForceStopStencil, InconclusiveHandoffIsNotMeasuredAgain)
{
    gpr::optim::ForceStopMeasurement prior;
    prior.measured = true;
    prior.first_order = false;
    prior.higher_order = false;
    prior.calls = 200;
    prior.lowest_modes = Eigen::MatrixXd::Zero(6, 2);
    prior.lowest_modes.col(0) << 1.0, 0.0, 0.0, 0.0, 0.0, 0.0;
    prior.lowest_modes.col(1) << 0.0, 1.0, 0.0, 0.0, 0.0, 0.0;
    prior.hessian = Eigen::MatrixXd::Identity(6, 6);
    gpr::optim::ForceStopStencilQuery query;
    query.requested = true;
    query.following_stage_owns_certificate = true;
    query.columns_already_measured = true;
    const auto plan = gpr::optim::planForceStopStencil(query);
    EXPECT_TRUE(plan.reuse_columns);
    EXPECT_TRUE(plan.hand_off);
    EXPECT_FALSE(plan.measure_stencil);
    EXPECT_FALSE(plan.defer_certificate);
    int measures = 0;
    int refines = 0;
    const auto outcome = gpr::optim::runForceStopCertificate(
        [&]() {
            ++measures;
            return gpr::optim::ForceStopMeasurement{};
        },
        [&]() {
            ++refines;
            return 1;
        },
        plan, &prior);
    EXPECT_EQ(measures, 0);
    EXPECT_EQ(refines, 0);
    EXPECT_EQ(outcome.calls, 0);
    EXPECT_TRUE(outcome.reused_columns);
    EXPECT_TRUE(outcome.hand_off);
    EXPECT_FALSE(outcome.certified);
    EXPECT_FALSE(outcome.needs_min_mode_escape);
    ASSERT_EQ(outcome.handed.lowest_modes.cols(), 2);
    EXPECT_NEAR(outcome.handed.lowest_modes.col(0).norm(), 1.0, 1e-12);
}

TEST(ForceStopStencil, HigherOrderHandoffDoesNotRefineHere)
{
    gpr::optim::ForceStopMeasurement prior;
    prior.measured = true;
    prior.first_order = false;
    prior.higher_order = true;
    prior.calls = 160;
    gpr::optim::ForceStopStencilQuery query;
    query.family = gpr::optim::SaddleSearchFamily::Neb;
    query.requested = true;
    query.following_stage_owns_certificate = true;
    query.columns_already_measured = true;
    const auto neb = gpr::optim::planForceStopStencil(query);
    query.family = gpr::optim::SaddleSearchFamily::Dimer;
    const auto dimer = gpr::optim::planForceStopStencil(query);
    EXPECT_EQ(neb.measure_stencil, dimer.measure_stencil);
    EXPECT_EQ(neb.hand_off, dimer.hand_off);
    EXPECT_EQ(neb.reuse_columns, dimer.reuse_columns);
    int measures = 0;
    const auto outcome = gpr::optim::runForceStopCertificate(
        [&]() {
            ++measures;
            return prior;
        },
        [&]() { return 4; }, neb, &prior);
    EXPECT_EQ(measures, 0);
    EXPECT_EQ(outcome.calls, 0);
    EXPECT_EQ(outcome.soft_refinements, 0);
    EXPECT_TRUE(outcome.hand_off);
    EXPECT_TRUE(outcome.higher_order);
    EXPECT_FALSE(outcome.needs_min_mode_escape);
}

TEST(ForceStopStencil, HeldColumnIsNotADifferentGeometry)
{
    Eigen::MatrixXd held(3, 2);
    held.col(0) << 0.0, 0.0, 0.0;
    held.col(1) << 1.0, 0.0, 0.0;
    EXPECT_EQ(gpr::optim::forceStopHeldColumn(held, held.col(1)), 1);
    Eigen::VectorXd elsewhere(3);
    elsewhere << 3.0, 0.0, 0.0;
    EXPECT_LT(gpr::optim::forceStopHeldColumn(held, elsewhere), 0);
}

// The Richardson pair resolves a positive mode inside the coarse
// antisymmetry. A positive refined bound certifies index one. A second
// mode below minus the coarse resolution certifies higher order.
TEST(StencilIndex, MeasuredIndexRefinesInsideTheResolution)
{
    constexpr double step = 0.01;
    // Quadratic saddle. An antisymmetric perturbation of the measured
    // columns, larger than the soft positive curvature, is the coarse
    // stencil's resolution. The Richardson pair measures the positive
    // curvature on the surface.
    const WeakModeSurface soft(1.0e-3, 0.0, 0.0);
    Eigen::MatrixXd columns(soft.dof, soft.dof);
    for (Eigen::Index j = 0; j < soft.dof; ++j) {
        Eigen::VectorXd shift = Eigen::VectorXd::Zero(soft.dof);
        shift(j) = step;
        columns.col(j) = (soft.gradient(soft.reference + shift) -
                          soft.gradient(soft.reference - shift)) /
                         (2.0 * step);
    }
    Eigen::MatrixXd skew = Eigen::MatrixXd::Zero(soft.dof, soft.dof);
    skew(0, 1) = 0.01;
    skew(1, 0) = -0.01;
    columns += skew;
    const auto coarse =
        gpr::optim::analyzeStencilIndex(columns, soft.reference, soft.masses);
    ASSERT_TRUE(coarse.valid);
    int unresolved = 0;
    int negative = 0;
    for (Eigen::Index i = 0; i < coarse.curvatures.size(); ++i) {
        const double value = coarse.curvatures(i);
        if (value < -coarse.resolution)
            ++negative;
        else if (!(value > coarse.resolution))
            ++unresolved;
    }
    EXPECT_EQ(negative, 1);
    EXPECT_GT(unresolved, 0)
        << coarse.curvatures.transpose() << " resolution " << coarse.resolution;
    const auto gradients = [&](const Eigen::MatrixXd& points) {
        Eigen::MatrixXd rows(points.cols(), points.rows());
        for (Eigen::Index i = 0; i < points.cols(); ++i)
            rows.row(i) = soft.gradient(points.col(i)).transpose();
        return rows;
    };
    const auto decided = gpr::optim::decideMeasuredIndex(
        columns, soft.reference, soft.masses, step, gradients);
    EXPECT_TRUE(decided.first_order)
        << decided.negative << " " << decided.unresolved;
    EXPECT_FALSE(decided.higher_order);
    EXPECT_EQ(decided.negative, 1);
    EXPECT_EQ(decided.unresolved, 0);

    const WeakModeSurface second(-0.05, 0.0, 0.0);
    const auto second_columns = [&] {
        Eigen::MatrixXd columns(second.dof, second.dof);
        for (Eigen::Index j = 0; j < second.dof; ++j) {
            Eigen::VectorXd shift = Eigen::VectorXd::Zero(second.dof);
            shift(j) = step;
            columns.col(j) = (second.gradient(second.reference + shift) -
                              second.gradient(second.reference - shift)) /
                             (2.0 * step);
        }
        return columns;
    }();
    const auto second_gradients = [&](const Eigen::MatrixXd& points) {
        Eigen::MatrixXd rows(points.cols(), points.rows());
        for (Eigen::Index i = 0; i < points.cols(); ++i)
            rows.row(i) = second.gradient(points.col(i)).transpose();
        return rows;
    };
    const auto kept =
        gpr::optim::decideMeasuredIndex(second_columns, second.reference,
                                        second.masses, step, second_gradients);
    EXPECT_FALSE(kept.first_order);
    EXPECT_TRUE(kept.higher_order);
    EXPECT_GE(kept.negative, 2);
    EXPECT_EQ(kept.unresolved, 0);
}

TEST(ForceStopStencil, OciNebCertifiesOnRequest)
{
    const auto dimer = requestedPlan(gpr::optim::SaddleSearchFamily::Dimer);
    const auto oci = requestedPlan(gpr::optim::SaddleSearchFamily::OciNeb);
    EXPECT_EQ(dimer.measure_stencil, oci.measure_stencil);
    EXPECT_EQ(dimer.resume_force_loop, oci.resume_force_loop);
    EXPECT_EQ(dimer.refine_soft_modes, oci.refine_soft_modes);
    EXPECT_TRUE(
        certificateFor(gpr::optim::SaddleSearchFamily::OciNeb, false, true)
            .certified);
}

TEST(StencilIndex, NoiseFloorKeepsAModeInsideTheOracleNoiseUncertified)
{
    // Four unit-mass atoms with a clear negative mode and a second mode
    // whose curvature, 1e-5, is far inside the gradient noise of the
    // oracle. The difference of the two refinement stencils is then one
    // noise sample, and without a noise floor the certificate can call the
    // soft mode negative. With the floor it must never report a higher
    // order, and it must still see the negative mode.
    Eigen::VectorXd positions(12);
    positions << 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 1.3;
    const Eigen::VectorXd masses = Eigen::VectorXd::Ones(4);
    const Eigen::MatrixXd basis =
        gpr::optim::vibrationalComplement(positions, masses);
    ASSERT_EQ(basis.cols(), 6);
    Eigen::VectorXd values(6);
    values << -0.5, 1.0e-5, 0.3, 0.5, 1.0, 2.0;
    const Eigen::MatrixXd hessian =
        basis * values.asDiagonal() * basis.transpose();
    const double step = 0.01;
    const double sigma = 1.0e-4;
    int higher = 0;
    int higher_without_floor = 0;
    int negative_seen = 0;
    for (unsigned seed = 1; seed <= 200; ++seed) {
        std::mt19937 engine(seed);
        std::normal_distribution<double> noise(0.0, sigma);
        const auto gradients = [&](const Eigen::MatrixXd& points) {
            Eigen::MatrixXd rows(points.cols(), points.rows());
            for (Eigen::Index j = 0; j < points.cols(); ++j) {
                Eigen::VectorXd g = hessian * (points.col(j) - positions);
                for (Eigen::Index i = 0; i < g.size(); ++i)
                    g(i) += noise(engine);
                rows.row(j) = g.transpose();
            }
            return rows;
        };
        Eigen::MatrixXd plus(12, 12), minus(12, 12);
        for (Eigen::Index i = 0; i < 12; ++i) {
            plus.col(i) = positions + step * Eigen::VectorXd::Unit(12, i);
            minus.col(i) = positions - step * Eigen::VectorXd::Unit(12, i);
        }
        const Eigen::MatrixXd columns =
            (gradients(plus) - gradients(minus)).transpose() / (2.0 * step);
        const auto index =
            gpr::optim::analyzeStencilIndex(columns, positions, masses);
        ASSERT_TRUE(index.valid);
        const auto certificate = gpr::optim::certifyStencilIndex(
            index, positions, masses, step, gradients, 0, 3.6);
        if (certificate.higher_order) ++higher;
        if (certificate.negative_upper < 0.0) ++negative_seen;
        const auto unfloored = gpr::optim::certifyStencilIndex(
            index, positions, masses, step, gradients);
        if (unfloored.higher_order) ++higher_without_floor;
    }
    // The draws are fixed, so this shows the defect the floor removes.
    EXPECT_GT(higher_without_floor, 0);
    EXPECT_EQ(higher, 0);
    EXPECT_GT(negative_seen, 190);
}

TEST(StencilIndex, FiniteMassWeightedDiagonalAvoidsOverflowInTheSum)
{
    const double large = std::numeric_limits<double>::max();
    Eigen::MatrixXd columns = Eigen::MatrixXd::Identity(3, 3);
    columns(0, 0) = large;
    columns(1, 0) = columns(0, 1) = 0.75 * large;
    const auto index = gpr::optim::analyzeStencilIndex(
        columns, Eigen::Vector3d::Zero(), Eigen::VectorXd::Constant(1, 4.0),
        nullptr, true);
    ASSERT_TRUE(index.valid);
    EXPECT_EQ(index.hessian(0, 0), large / 4.0);
    EXPECT_EQ(index.hessian(1, 0), columns(1, 0) / 4.0);
    EXPECT_EQ(index.hessian(0, 1), index.hessian(1, 0));
    EXPECT_TRUE(index.curvatures.allFinite());
}

TEST(StencilIndex, CoordinateAxesMustBeDistinctUnitColumns)
{
    Eigen::MatrixXd directions = Eigen::MatrixXd::Identity(6, 4);
    directions.col(2).swap(directions.col(0));
    EXPECT_TRUE(gpr::optim::directionsAreCoordinateAxes(directions));
    directions(0, 0) = 1.0;
    EXPECT_FALSE(gpr::optim::directionsAreCoordinateAxes(directions));
    directions.col(0) = directions.col(1);
    EXPECT_FALSE(gpr::optim::directionsAreCoordinateAxes(directions));
    directions.col(0).setZero();
    EXPECT_FALSE(gpr::optim::directionsAreCoordinateAxes(directions));
}

TEST(StencilIndex, HeldGeometryKeepsEveryMeasuredCoordinate)
{
    // Frozen atoms hold the four atoms here: a rigid motion of them costs
    // energy like any other displacement, so twelve coordinates have twelve
    // modes. The free molecule has six.
    Eigen::VectorXd positions(12);
    positions << 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 1.3;
    const Eigen::VectorXd masses = Eigen::VectorXd::Constant(4, 2.0);
    Eigen::VectorXd values(12);
    values << -1.0, -0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0;
    const Eigen::MatrixXd columns = values.asDiagonal();
    const auto held = gpr::optim::analyzeStencilIndex(
        columns, positions, masses, nullptr, /*anchored=*/true);
    ASSERT_TRUE(held.valid);
    ASSERT_EQ(held.curvatures.size(), 12);
    EXPECT_TRUE(held.curvatures.isApprox(0.5 * values, 1.0e-14));
    const auto free =
        gpr::optim::analyzeStencilIndex(columns, positions, masses);
    ASSERT_TRUE(free.valid);
    EXPECT_EQ(free.curvatures.size(), 6);

    // With the measured directions named, the modes are theirs alone.
    Eigen::MatrixXd measured = Eigen::MatrixXd::Zero(12, 9);
    measured.bottomRows(9).setIdentity();
    const auto moving = gpr::optim::analyzeStencilIndex(
        columns, positions, masses, &measured, /*anchored=*/true);
    ASSERT_TRUE(moving.valid);
    ASSERT_EQ(moving.curvatures.size(), 9);
    EXPECT_TRUE(moving.curvatures.isApprox(0.5 * values.tail(9), 1.0e-14));
    EXPECT_TRUE((moving.modes.topRows(3).array() == 0.0).all());

    // No coordinate moves when every atom is frozen.
    const Eigen::MatrixXd none(12, 0);
    EXPECT_FALSE(gpr::optim::analyzeStencilIndex(columns, positions, masses,
                                                 &none, /*anchored=*/true)
                     .valid);
}
