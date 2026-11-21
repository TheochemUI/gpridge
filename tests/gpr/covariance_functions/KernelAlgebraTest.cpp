// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <vector>

#include "composed_kernel_reference.h"
#include "gpr/auxiliary/InternalCoordinates.h"
#include "gpr/covariance_functions/KernelAlgebra.h"
#include "gpr/covariance_functions/RadialProfile.h"

namespace {

using namespace gpr::composed_kernel_reference;

double gammaBound(Eigen::Index operations)
{
    const double unit_roundoff = std::numeric_limits<double>::epsilon() / 2.0;
    const double product = static_cast<double>(operations) * unit_roundoff;
    return product / (1.0 - product);
}

double derivativeStep(double coordinate_scale)
{
    return std::cbrt(std::numeric_limits<double>::epsilon()) *
           std::max(1.0, coordinate_scale);
}

double mixedSecondStep(double coordinate_scale)
{
    return std::pow(std::numeric_limits<double>::epsilon(), 0.25) *
           std::max(1.0, coordinate_scale);
}

double derivativeTolerance(double fine, double coarse)
{
    const double truncation = std::abs(fine - coarse);
    const double scale = std::max({1.0, std::abs(fine), std::abs(coarse)});
    return truncation +
           std::sqrt(std::numeric_limits<double>::epsilon()) * scale;
}

double symPyTolerance(double expected)
{
    return gammaBound(64) * std::max(1.0, std::abs(expected));
}

gpr::Ard referenceArd(double variance)
{
    return gpr::Ard::anisotropic((Eigen::VectorXd(2) << 0.8, 1.1).finished(),
                                 variance);
}

Eigen::MatrixXd row2(double a, double b)
{
    Eigen::MatrixXd point(1, 2);
    point << a, b;
    return point;
}

double blockAt(const gpr::KernelExpr& kernel, Eigen::Index left,
               Eigen::Index right)
{
    return kernel.get()->covarianceBlock(row2(0.3, -0.2), row2(-0.1, 0.4), left,
                                         right)(0, 0);
}

void expectSymPyBlocks(const gpr::KernelExpr& kernel, double ee, double ge0,
                       double eg1, double gg01, double gg00)
{
    EXPECT_NEAR(blockAt(kernel, -1, -1), ee, symPyTolerance(ee));
    EXPECT_NEAR(blockAt(kernel, 0, -1), ge0, symPyTolerance(ge0));
    EXPECT_NEAR(blockAt(kernel, -1, 1), eg1, symPyTolerance(eg1));
    EXPECT_NEAR(blockAt(kernel, 0, 1), gg01, symPyTolerance(gg01));
    EXPECT_NEAR(blockAt(kernel, 0, 0), gg00, symPyTolerance(gg00));
}

void checkFirstAndSecondDerivativesFD(const gpr::KernelOperator& kernel,
                                      const Eigen::MatrixXd& left,
                                      const Eigen::MatrixXd& right)
{
    const Eigen::Index dim = left.cols();
    const auto val = [&](const Eigen::MatrixXd& l, const Eigen::MatrixXd& r,
                         Eigen::Index lc, Eigen::Index rc) {
        return kernel.covarianceBlock(l, r, lc, rc)(0, 0);
    };

    for (Eigen::Index a = 0; a < dim; ++a) {
        const double h_l = derivativeStep(std::abs(left(0, a)));
        const auto left_quotient = [&](double h) {
            Eigen::MatrixXd lp = left;
            Eigen::MatrixXd lm = left;
            lp(0, a) += h;
            lm(0, a) -= h;
            return (val(lp, right, -1, -1) - val(lm, right, -1, -1)) /
                   (2.0 * h);
        };
        const double l_fine = left_quotient(h_l);
        const double l_coarse = left_quotient(2.0 * h_l);
        EXPECT_NEAR(val(left, right, a, -1), l_fine,
                    derivativeTolerance(l_fine, l_coarse))
            << "left gradient channel " << a;
    }

    for (Eigen::Index b = 0; b < dim; ++b) {
        const double h_r = derivativeStep(std::abs(right(0, b)));
        const auto right_quotient = [&](double h) {
            Eigen::MatrixXd rp = right;
            Eigen::MatrixXd rm = right;
            rp(0, b) += h;
            rm(0, b) -= h;
            return (val(left, rp, -1, -1) - val(left, rm, -1, -1)) / (2.0 * h);
        };
        const double r_fine = right_quotient(h_r);
        const double r_coarse = right_quotient(2.0 * h_r);
        EXPECT_NEAR(val(left, right, -1, b), r_fine,
                    derivativeTolerance(r_fine, r_coarse))
            << "right gradient channel " << b;
    }

    for (Eigen::Index a = 0; a < dim; ++a) {
        for (Eigen::Index b = 0; b < dim; ++b) {
            const double h_r = derivativeStep(std::abs(right(0, b)));
            const auto mixed_from_grad = [&](double h) {
                Eigen::MatrixXd rp = right;
                Eigen::MatrixXd rm = right;
                rp(0, b) += h;
                rm(0, b) -= h;
                return (val(left, rp, a, -1) - val(left, rm, a, -1)) /
                       (2.0 * h);
            };
            const double m_fine = mixed_from_grad(h_r);
            const double m_coarse = mixed_from_grad(2.0 * h_r);
            EXPECT_NEAR(val(left, right, a, b), m_fine,
                        derivativeTolerance(m_fine, m_coarse))
                << "mixed (a,b)=(" << a << "," << b << ") via grad FD";

            const double ha = mixedSecondStep(std::abs(left(0, a)));
            const double hb = mixedSecondStep(std::abs(right(0, b)));
            const auto mixed_from_energy = [&](double scale) {
                const double sa = scale * ha;
                const double sb = scale * hb;
                Eigen::MatrixXd lp = left;
                Eigen::MatrixXd lm = left;
                Eigen::MatrixXd rp = right;
                Eigen::MatrixXd rm = right;
                lp(0, a) += sa;
                lm(0, a) -= sa;
                rp(0, b) += sb;
                rm(0, b) -= sb;
                return (val(lp, rp, -1, -1) - val(lp, rm, -1, -1) -
                        val(lm, rp, -1, -1) + val(lm, rm, -1, -1)) /
                       (4.0 * sa * sb);
            };
            const double e_fine = mixed_from_energy(1.0);
            const double e_coarse = mixed_from_energy(2.0);
            EXPECT_NEAR(val(left, right, a, b), e_fine,
                        derivativeTolerance(e_fine, e_coarse))
                << "mixed (a,b)=(" << a << "," << b << ") via 4-pt energy FD";
        }
    }
}

void expectSameJointCovariance(const gpr::KernelExpr& left_expr,
                               const gpr::KernelExpr& right_expr,
                               const Eigen::MatrixXd& points)
{
    const Eigen::MatrixXd got =
        left_expr.get()->jointEnergyGradientCovariance(points);
    const Eigen::MatrixXd expected =
        right_expr.get()->jointEnergyGradientCovariance(points);
    ASSERT_EQ(got.rows(), expected.rows());
    ASSERT_EQ(got.cols(), expected.cols());
    const double scale = std::max(
        {1.0, got.cwiseAbs().maxCoeff(), expected.cwiseAbs().maxCoeff()});
    const double tol = gammaBound(128) * scale;
    for (Eigen::Index j = 0; j < got.cols(); ++j) {
        for (Eigen::Index i = 0; i < got.rows(); ++i) {
            EXPECT_NEAR(got(i, j), expected(i, j), tol)
                << "entry (" << i << "," << j << ")";
        }
    }
}

void expectPositiveSemidefinite(const gpr::KernelExpr& expr,
                                const Eigen::MatrixXd& points)
{
    const Eigen::MatrixXd gram =
        expr.get()->jointEnergyGradientCovariance(points);
    ASSERT_EQ(gram.rows(), gram.cols());
    const double symmetry_tol =
        gammaBound(points.cols() + 16) * std::max(1.0, gram.norm());
    EXPECT_LE((gram - gram.transpose()).cwiseAbs().maxCoeff(), symmetry_tol);

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(
        0.5 * (gram + gram.transpose()));
    ASSERT_EQ(eig.info(), Eigen::Success);
    const double psd_floor =
        -gammaBound(gram.rows() * 8) *
        std::max(1.0, eig.eigenvalues().cwiseAbs().maxCoeff());
    EXPECT_GE(eig.eigenvalues().minCoeff(), psd_floor);
}

gpr::AtomsConfiguration waterLikeTriatomicConfig()
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.type.resize(1, 3);
    cfg.atoms_mov.type << 0, 1, 1;
    cfg.atomicNrs.resize(1, 3);
    cfg.atomicNrs << 8, 1, 1;
    cfg.is_frozen.resize(1, 3);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.positions.resize(1, 9);
    cfg.positions << 0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0;
    cfg.atoms_froz_active.type.resize(1, 0);
    cfg.atoms_froz_active.positions.resize(1, 0);
    cfg.pairtype.resize(2, 2);
    cfg.pairtype << 0, 1, 1, 2;
    cfg.n_pt = 3;
    return cfg;
}

}  // namespace

TEST(KernelAlgebra, BaseRadialsConstantAndLinearMatchSympy)
{
    expectSymPyBlocks(gpr::Kernel::squaredExponential(referenceArd(1.3)),
                      k_se_ee, k_se_ge0, k_se_eg1, k_se_gg01, k_se_gg00);
    expectSymPyBlocks(gpr::Kernel::matern52(referenceArd(0.7)), k_matern_ee,
                      k_matern_ge0, k_matern_eg1, k_matern_gg01, k_matern_gg00);
    expectSymPyBlocks(gpr::Kernel::constant(0.9), k_constant_ee, k_constant_ge0,
                      k_constant_eg1, k_constant_gg01, k_constant_gg00);
    expectSymPyBlocks(
        gpr::Kernel::linear((Eigen::VectorXd(2) << 0.6, 1.2).finished(),
                            (Eigen::VectorXd(2) << 0.1, -0.3).finished()),
        k_linear_ee, k_linear_ge0, k_linear_eg1, k_linear_gg01, k_linear_gg00);
}

TEST(KernelAlgebra, BaseRadialsStayFiniteAtExtremeFiniteSeparations)
{
    const Eigen::MatrixXd origin = row2(0.0, 0.0);
    for (const auto& kernel:
         {gpr::Kernel::squaredExponential(referenceArd(1.3)),
          gpr::Kernel::matern52(referenceArd(1.3))}) {
        const Eigen::MatrixXd huge = row2(1e308, 0.0);
        for (Eigen::Index lc = -1; lc < 2; ++lc) {
            for (Eigen::Index rc = -1; rc < 2; ++rc) {
                const double value =
                    kernel.get()->covarianceBlock(origin, huge, lc, rc)(0, 0);
                EXPECT_TRUE(std::isfinite(value))
                    << "huge separation channels " << lc << ", " << rc;
                EXPECT_EQ(value, 0.0)
                    << "huge separation channels " << lc << ", " << rc;
            }
        }

        const Eigen::MatrixXd subnormal =
            row2(0.0, std::numeric_limits<double>::denorm_min());
        for (Eigen::Index lc = -1; lc < 2; ++lc) {
            for (Eigen::Index rc = -1; rc < 2; ++rc) {
                EXPECT_TRUE(std::isfinite(kernel.get()->covarianceBlock(
                    origin, subnormal, lc, rc)(0, 0)))
                    << "subnormal separation channels " << lc << ", " << rc;
            }
        }
    }

    for (const auto family: {gpr::radial::Family::SquaredExponential,
                             gpr::radial::Family::Matern52}) {
        for (const double radius:
             {std::numeric_limits<double>::denorm_min(), 1e308}) {
            const gpr::radial::Profile profile =
                gpr::radial::evaluate(family, 1.3, radius);
            EXPECT_TRUE(std::isfinite(profile.f0));
            EXPECT_TRUE(std::isfinite(profile.f1));
            EXPECT_TRUE(std::isfinite(profile.f2));
            EXPECT_TRUE(std::isfinite(profile.f3_times_r));
        }
    }
}

TEST(KernelAlgebra, SumProductAndScaleMatchSympy)
{
    const auto se = gpr::Kernel::squaredExponential(referenceArd(1.3));
    const auto matern = gpr::Kernel::matern52(referenceArd(0.7));
    expectSymPyBlocks(se + matern, k_sum_ee, k_sum_ge0, k_sum_eg1, k_sum_gg01,
                      k_sum_gg00);
    expectSymPyBlocks(se * matern, k_product_ee, k_product_ge0, k_product_eg1,
                      k_product_gg01, k_product_gg00);
    expectSymPyBlocks(0.7 * se, k_scale_ee, k_scale_ge0, k_scale_eg1,
                      k_scale_gg01, k_scale_gg00);
}

TEST(KernelAlgebra,
     ActiveDimsLeadingAndTrailingWarpPullbackGroupAndPeriodMatchSympy)
{
    const auto se = gpr::Kernel::squaredExponential(referenceArd(1.3));
    expectSymPyBlocks(
        gpr::Kernel::activeDims({0}, gpr::Kernel::squaredExponential(
                                         gpr::Ard::isotropic(0.8, 1.3))),
        k_active0_ee, k_active0_ge0, k_active0_eg1, k_active0_gg01,
        k_active0_gg00);
    expectSymPyBlocks(
        gpr::Kernel::activeDims({1}, gpr::Kernel::squaredExponential(
                                         gpr::Ard::isotropic(1.1, 1.3))),
        k_active_ee, k_active_ge0, k_active_eg1, k_active_gg01, k_active_gg00);
    expectSymPyBlocks(gpr::Kernel::warp(
                          [](double value, double& warped, double& derivative) {
                              warped = value + 0.1 * value * value * value;
                              derivative = 1.0 + 0.3 * value * value;
                          },
                          se),
                      k_warp_ee, k_warp_ge0, k_warp_eg1, k_warp_gg01,
                      k_warp_gg00);

    Eigen::MatrixXd jacobian(2, 2);
    jacobian << 1.0, 0.5, 0.0, 1.5;
    expectSymPyBlocks(
        gpr::Kernel::changeOfVariables(
            [jacobian](const Eigen::VectorXd& input, Eigen::VectorXd& value,
                       Eigen::MatrixXd& jac) {
                value = jacobian * input;
                jac = jacobian;
            },
            2, se),
        k_pullback_ee, k_pullback_ge0, k_pullback_eg1, k_pullback_gg01,
        k_pullback_gg00);

    const auto swap = gpr::InvariantGroup::swap(0, 1, 2);
    expectSymPyBlocks(se * gpr::Kernel::invariant(swap), k_invariant_ee,
                      k_invariant_ge0, k_invariant_eg1, k_invariant_gg01,
                      k_invariant_gg00);

    std::vector<Eigen::VectorXd> shifts = {
        Eigen::VectorXd::Zero(2), (Eigen::VectorXd(2) << 0.5, 0.0).finished(),
        (Eigen::VectorXd(2) << -0.5, 0.0).finished()};
    expectSymPyBlocks(se * gpr::Kernel::periodize(shifts), k_period_ee,
                      k_period_ge0, k_period_eg1, k_period_gg01, k_period_gg00);
}

TEST(KernelAlgebra, KennedyOHaganBlocksMatchSympyAndFiniteDifferences)
{
    const gpr::KennedyOHagan koh(
        0.6, gpr::Kernel::squaredExponential(referenceArd(1.3)),
        gpr::Kernel::matern52(referenceArd(0.7)));
    const auto left = row2(0.3, -0.2);
    const auto right = row2(-0.1, 0.4);
    const auto check = [&](gpr::KennedyOHagan::Fidelity a,
                           gpr::KennedyOHagan::Fidelity b, Eigen::Index lc,
                           Eigen::Index rc, double expect) {
        EXPECT_NEAR(koh.covarianceBlock(a, b, left, right, lc, rc)(0, 0),
                    expect, symPyTolerance(expect));
    };
    using F = gpr::KennedyOHagan::Fidelity;
    check(F::Low, F::High, -1, -1, k_koh_lh_ee);
    check(F::Low, F::High, 0, -1, k_koh_lh_ge0);
    check(F::Low, F::High, -1, 1, k_koh_lh_eg1);
    check(F::Low, F::High, 0, 1, k_koh_lh_gg01);
    check(F::Low, F::High, 0, 0, k_koh_lh_gg00);
    check(F::High, F::High, -1, -1, k_koh_hh_ee);
    check(F::High, F::High, 0, -1, k_koh_hh_ge0);
    check(F::High, F::High, -1, 1, k_koh_hh_eg1);
    check(F::High, F::High, 0, 1, k_koh_hh_gg01);
    check(F::High, F::High, 0, 0, k_koh_hh_gg00);
}

TEST(KernelAlgebra, AllComposedOperatorsMatchFirstAndSecondFiniteDifferences)
{
    std::mt19937_64 rng(20261119ULL);
    std::uniform_real_distribution<double> coord(-0.7, 0.7);

    Eigen::MatrixXd left3(1, 3);
    Eigen::MatrixXd right3(1, 3);
    for (int d = 0; d < 3; ++d) {
        left3(0, d) = coord(rng);
        right3(0, d) = coord(rng);
    }

    const auto se3 = gpr::Kernel::squaredExponential(gpr::Ard::anisotropic(
        (Eigen::VectorXd(3) << 0.7, 1.1, 0.9).finished(), 1.4));
    const auto mat3 = gpr::Kernel::matern52(gpr::Ard::anisotropic(
        (Eigen::VectorXd(3) << 0.85, 0.65, 1.25).finished(), 0.9));
    const auto lin3 =
        gpr::Kernel::linear((Eigen::VectorXd(3) << 0.4, 0.8, 1.1).finished(),
                            (Eigen::VectorXd(3) << 0.1, -0.2, 0.3).finished());
    const auto cst3 = gpr::Kernel::constant(0.6);
    const auto active_lead = gpr::Kernel::activeDims(
        {0, 2},
        gpr::Kernel::matern52(gpr::Ard::anisotropic(
            (Eigen::VectorXd(2) << 0.75, 1.15).finished(), 1.2)),
        3);
    const auto warped = gpr::Kernel::warp(
        [](double x, double& y, double& dy) {
            y = std::sinh(0.6 * x);
            dy = 0.6 * std::cosh(0.6 * x);
        },
        se3 * mat3);
    const auto inv3 =
        (se3 + 0.5 * lin3) *
        gpr::Kernel::invariant(gpr::InvariantGroup::swap(0, 2, 3));
    const auto per3 =
        se3 * gpr::Kernel::periodize(
                  {Eigen::VectorXd::Zero(3),
                   (Eigen::VectorXd(3) << 0.8, -0.3, 0.0).finished(),
                   (Eigen::VectorXd(3) << -0.8, 0.3, 0.0).finished()});
    const auto composite =
        1.2 * (se3 * mat3) + active_lead + warped + cst3 + inv3 + per3;

    for (const auto& k:
         {se3, mat3, lin3, cst3, active_lead, warped, inv3, per3, composite}) {
        checkFirstAndSecondDerivativesFD(*k.get(), left3, right3);
    }

    // Coincident point x == y for Matern 5/2 + SE product (verifies C^2 limit
    // at r = 0).
    checkFirstAndSecondDerivativesFD(*(se3 * mat3).get(), left3, left3);

    // Per-species kernel on triatomic (O + 2 H, 9 Cartesian coordinates).
    const auto tri_cfg = waterLikeTriatomicConfig();
    const auto k_oxygen =
        gpr::Kernel::squaredExponential(gpr::Ard::isotropic(0.9, 1.5));
    const auto k_hydrogen = gpr::Kernel::matern52(gpr::Ard::anisotropic(
        (Eigen::VectorXd(6) << 0.7, 0.8, 0.9, 0.7, 0.8, 0.9).finished(), 0.8));
    const auto k_species =
        gpr::Kernel::perSpecies(tri_cfg, {{8, k_oxygen}, {1, k_hydrogen}});
    Eigen::MatrixXd tri_left(1, 9);
    Eigen::MatrixXd tri_right(1, 9);
    tri_left << 0.02, -0.01, 0.03, 0.95, 0.04, -0.02, -0.25, 0.91, 0.05;
    tri_right << -0.03, 0.02, -0.01, 1.01, -0.03, 0.04, -0.21, 0.96, -0.04;
    checkFirstAndSecondDerivativesFD(*k_species.get(), tri_left, tri_right);

    // Inverse-distance pullback on triatomic configuration.
    const auto k_inv_dist = gpr::Kernel::inverseDistance(
        tri_cfg, gpr::Kernel::matern52(gpr::Ard::isotropic(0.6, 1.1)));
    checkFirstAndSecondDerivativesFD(*k_inv_dist.get(), tri_left, tri_right);
}

TEST(KernelAlgebra, AlgebraicRingIdentitiesWarpCompositionAndGramPSD)
{
    Eigen::MatrixXd pts(4, 3);
    pts << 0.0, 0.1, -0.2, 0.4, -0.3, 0.2, -0.5, 0.2, 0.6, 0.3, 0.5, -0.4;

    const auto k1 = gpr::Kernel::squaredExponential(gpr::Ard::anisotropic(
        (Eigen::VectorXd(3) << 0.8, 1.2, 0.9).finished(), 1.3));
    const auto k2 = gpr::Kernel::matern52(gpr::Ard::anisotropic(
        (Eigen::VectorXd(3) << 0.7, 0.9, 1.4).finished(), 0.8));
    const auto k3 =
        gpr::Kernel::linear((Eigen::VectorXd(3) << 0.5, 0.3, 0.7).finished());

    // Commutativity of sum and product.
    expectSameJointCovariance(k1 + k2, k2 + k1, pts);
    expectSameJointCovariance(k1 * k2, k2 * k1, pts);

    // Associativity of sum and product.
    expectSameJointCovariance((k1 + k2) + k3, k1 + (k2 + k3), pts);
    expectSameJointCovariance((k1 * k2) * k3, k1 * (k2 * k3), pts);

    // Distributivity of product over sum.
    expectSameJointCovariance(k1 * (k2 + k3), k1 * k2 + k1 * k3, pts);
    expectSameJointCovariance((k1 + k2) * k3, k1 * k3 + k2 * k3, pts);

    // Scalar bilinearity.
    expectSameJointCovariance((0.4 + 1.1) * k1, 0.4 * k1 + 1.1 * k1, pts);
    expectSameJointCovariance((0.6 * k1) * (1.5 * k2), (0.6 * 1.5) * (k1 * k2),
                              pts);
    expectSameJointCovariance(k1 * 1.7, 1.7 * k1, pts);

    // Warp composition: warp(w1, warp(w2, K)) == warp(w2 o w1, K).
    const auto w1 = [](double x, double& y, double& dy) {
        y = 1.2 * x + 0.15 * x * x;
        dy = 1.2 + 0.30 * x;
    };
    const auto w2 = [](double u, double& z, double& dz) {
        z = std::tanh(0.5 * u);
        const double ch = std::cosh(0.5 * u);
        dz = 0.5 / (ch * ch);
    };
    const auto nested_warp = gpr::Kernel::warp(w1, gpr::Kernel::warp(w2, k1));
    const auto composed_warp = gpr::Kernel::warp(
        [&](double x, double& z, double& dz) {
            double u = 0.0;
            double du = 0.0;
            double dz_du = 0.0;
            w1(x, u, du);
            w2(u, z, dz_du);
            dz = dz_du * du;
        },
        k1);
    expectSameJointCovariance(nested_warp, composed_warp, pts);

    // Dimension-polymorphic isotropic warp must not lock dimension on first
    // call.
    const auto iso_warped = gpr::Kernel::warp(
        w2, gpr::Kernel::squaredExponential(gpr::Ard::isotropic(0.9, 1.1)));
    EXPECT_EQ(iso_warped.get()
                  ->covarianceBlock(row2(0.1, 0.2), row2(0.3, -0.1), -1, -1)
                  .rows(),
              1);
    EXPECT_EQ(iso_warped.get()->covarianceBlock(pts, pts, -1, -1).rows(), 4);

    // Per-species mask annihilates cross-species derivative blocks.
    const auto tri_cfg = waterLikeTriatomicConfig();
    const auto oxygen_only = gpr::Kernel::speciesActiveDims(
        tri_cfg, 8,
        gpr::Kernel::squaredExponential(gpr::Ard::isotropic(0.8, 1.2)));
    Eigen::MatrixXd tri_pts(3, 9);
    tri_pts << 0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0, 0.1, -0.1, 0.05,
        1.02, 0.03, -0.02, -0.20, 0.95, 0.04, -0.05, 0.08, -0.03, 0.91, -0.04,
        0.06, -0.28, 0.89, -0.02;
    for (Eigen::Index h_coord = 3; h_coord < 9; ++h_coord) {
        EXPECT_DOUBLE_EQ(oxygen_only.get()
                             ->covarianceBlock(tri_pts, tri_pts, h_coord, -1)
                             .cwiseAbs()
                             .maxCoeff(),
                         0.0);
        EXPECT_DOUBLE_EQ(oxygen_only.get()
                             ->covarianceBlock(tri_pts, tri_pts, 0, h_coord)
                             .cwiseAbs()
                             .maxCoeff(),
                         0.0);
    }

    // Joint [E; G] Gram matrices are symmetric positive semidefinite,
    // including group averages and periodizations of nonstationary kernels.
    const auto invariant_k1 =
        k1 * gpr::Kernel::invariant(gpr::InvariantGroup::swap(0, 2, 3));
    const auto periodized_warp =
        nested_warp * gpr::Kernel::periodize(
                          {Eigen::VectorXd::Zero(3),
                           (Eigen::VectorXd(3) << 0.7, 0.0, -0.2).finished(),
                           (Eigen::VectorXd(3) << -0.4, 0.3, 0.0).finished()});
    for (const auto& expr: {k1, k2, k3, k1 + k2, k1 * k2,
                            k1 * (k2 + k3) + gpr::Kernel::constant(0.4),
                            nested_warp, invariant_k1, periodized_warp}) {
        expectPositiveSemidefinite(expr, pts);
    }
    expectPositiveSemidefinite(oxygen_only, tri_pts);
}

TEST(KernelAlgebra, InternalCoordinatePullbackAgreesWithTheChart)
{
    const Eigen::VectorXd anchor = Eigen::VectorXd::Zero(2);
    const auto chart = std::make_shared<gpr::geometry::AffineCoordinateChart>(
        anchor, Eigen::MatrixXd(0, 2));
    const auto se = gpr::Kernel::squaredExponential(referenceArd(1.3));
    const auto pulled = gpr::Kernel::internalCoordinates(chart, se);
    expectSymPyBlocks(pulled, k_se_ee, k_se_ge0, k_se_eg1, k_se_gg01,
                      k_se_gg00);
}

namespace {

Eigen::MatrixXd permuted(const Eigen::MatrixXd& rows,
                         const std::vector<Eigen::Index>& sigma)
{
    Eigen::MatrixXd out(rows.rows(), rows.cols());
    for (Eigen::Index i = 0; i < rows.cols(); ++i) {
        out.col(i) = rows.col(sigma[static_cast<std::size_t>(i)]);
    }
    return out;
}

}  // namespace

// k_G(x, y) = |G|^-2 sum_{g,h} k(g x, h y) is invariant under the group action
// on either argument alone. A diagonal sum over g only is invariant under the
// simultaneous action and collapses to |G| k for an isotropic k.
TEST(KernelAlgebra, InvariantKernelIsTheReynoldsAverageInEachArgument)
{
    const auto iso = gpr::Kernel::squaredExponential(gpr::Ard::isotropic(1.0));
    const auto swapped =
        iso * gpr::Kernel::invariant(gpr::InvariantGroup::swap(0, 1, 2));
    const double same = swapped.get()->covarianceBlock(
        row2(1.0, 0.0), row2(1.0, 0.0), -1, -1)(0, 0);
    const double mirrored = swapped.get()->covarianceBlock(
        row2(0.0, 1.0), row2(1.0, 0.0), -1, -1)(0, 0);
    EXPECT_NEAR(same, mirrored, symPyTolerance(same));
    // (k(0) + k(sqrt 2)) / 2 for the unit squared exponential.
    EXPECT_NEAR(same, 0.5 * (1.0 + std::exp(-1.0)), symPyTolerance(1.0));

    const std::vector<std::vector<Eigen::Index>> cycle = {
        {0, 1, 2}, {1, 2, 0}, {2, 0, 1}};
    const gpr::InvariantGroup group(cycle);
    const auto base = gpr::Kernel::matern52(gpr::Ard::anisotropic(
        (Eigen::VectorXd(3) << 0.7, 1.2, 0.9).finished(), 1.1));
    const auto kernel = gpr::Kernel::invariant(group, base);
    Eigen::MatrixXd x(1, 3);
    Eigen::MatrixXd y(1, 3);
    x << 0.3, -0.4, 0.8;
    y << -0.2, 0.5, 0.1;

    double reynolds = 0.0;
    for (const auto& g: cycle) {
        for (const auto& h: cycle) {
            reynolds += base.get()->covarianceBlock(
                permuted(x, g), permuted(y, h), -1, -1)(0, 0);
        }
    }
    reynolds /= 9.0;
    const double energy = kernel.get()->covarianceBlock(x, y, -1, -1)(0, 0);
    EXPECT_NEAR(energy, reynolds, symPyTolerance(reynolds));

    for (const auto& sigma: cycle) {
        const Eigen::MatrixXd gx = permuted(x, sigma);
        const Eigen::MatrixXd gy = permuted(y, sigma);
        const double tol = symPyTolerance(energy);
        EXPECT_NEAR(kernel.get()->covarianceBlock(gx, y, -1, -1)(0, 0), energy,
                    tol);
        EXPECT_NEAR(kernel.get()->covarianceBlock(x, gy, -1, -1)(0, 0), energy,
                    tol);
        // f(g x) = f(x) gives d f / d x_{sigma(p)} at x = d f / d x_p at g x.
        for (Eigen::Index p = 0; p < 3; ++p) {
            const Eigen::Index c = sigma[static_cast<std::size_t>(p)];
            const double at_x =
                kernel.get()->covarianceBlock(x, y, c, -1)(0, 0);
            const double at_gx =
                kernel.get()->covarianceBlock(gx, y, p, -1)(0, 0);
            EXPECT_NEAR(at_gx, at_x, symPyTolerance(at_x)) << "channel " << p;
            for (Eigen::Index q = 0; q < 3; ++q) {
                const Eigen::Index d = sigma[static_cast<std::size_t>(q)];
                const double gg_x =
                    kernel.get()->covarianceBlock(x, y, c, d)(0, 0);
                const double gg_g =
                    kernel.get()->covarianceBlock(gx, gy, p, q)(0, 0);
                EXPECT_NEAR(gg_g, gg_x, symPyTolerance(gg_x));
            }
        }
    }
}

// A one-sided image sum over S = {-1, 0, 1} of a unit squared exponential with
// length 0.2 on X = {0, 1, 2} has Gram [[1,1,0],[1,1,1],[0,1,1]] up to
// exp(-12.5) and eigenvalue 1 - sqrt(2). The double sum over S is a Gram matrix
// of image-summed features and stays positive semidefinite.
TEST(KernelAlgebra, PeriodizationIsPositiveSemidefiniteAndSymmetric)
{
    const auto se = gpr::Kernel::squaredExponential(gpr::Ard::isotropic(0.2));
    const std::vector<Eigen::VectorXd> shifts = {
        Eigen::VectorXd::Constant(1, -1.0), Eigen::VectorXd::Zero(1),
        Eigen::VectorXd::Constant(1, 1.0)};
    const auto periodic = gpr::Kernel::periodize(shifts, se);
    Eigen::MatrixXd x(3, 1);
    x << 0.0, 1.0, 2.0;

    const Eigen::MatrixXd energy =
        periodic.get()->covarianceBlock(x, x, -1, -1);
    EXPECT_EQ((energy - energy.transpose()).cwiseAbs().maxCoeff(), 0.0);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(energy);
    ASSERT_EQ(eig.info(), Eigen::Success);
    EXPECT_GE(eig.eigenvalues().minCoeff(),
              -gammaBound(energy.rows() * 8) *
                  eig.eigenvalues().cwiseAbs().maxCoeff());
    // Each image pair (s, t) with x_i + s = x_j + t contributes one; the
    // remaining pairs are at least one length 0.2 apart in units of 1.
    Eigen::MatrixXd counts(3, 3);
    counts << 3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0;
    const double far = std::exp(-0.5 * 25.0);
    for (Eigen::Index i = 0; i < 3; ++i) {
        for (Eigen::Index j = 0; j < 3; ++j) {
            EXPECT_NEAR(energy(i, j), counts(i, j) / 3.0, 6.0 * far)
                << "entry " << i << "," << j;
        }
    }
    expectPositiveSemidefinite(periodic, x);

    // A nonstationary inner kernel gives a symmetric Gram matrix as well.
    const auto warped = gpr::Kernel::warp(
        [](double v, double& w, double& dw) {
            w = v + 0.2 * v * v * v;
            dw = 1.0 + 0.6 * v * v;
        },
        gpr::Kernel::squaredExponential(gpr::Ard::isotropic(0.8)));
    const auto warped_periodic = gpr::Kernel::periodize(shifts, warped);
    Eigen::MatrixXd y(4, 1);
    y << -0.3, 0.1, 0.45, 0.9;
    const Eigen::MatrixXd joint =
        warped_periodic.get()->jointEnergyGradientCovariance(y);
    EXPECT_EQ((joint - joint.transpose()).cwiseAbs().maxCoeff(), 0.0);
    expectPositiveSemidefinite(warped_periodic, y);
}

// Squared distances overflow once |x - y| / l exceeds 1.3e154. Each block is
// a polynomial in z = (x - y) / l times exp(-r^2/2) or exp(-sqrt(5) r), so the
// value is exactly zero in double precision there and must not become NaN.
TEST(KernelAlgebra, RadialBlocksStayExactAtExtremeSeparation)
{
    for (const bool matern: {false, true}) {
        for (const auto& [separation, length]:
             {std::pair{1e160, 1.0}, std::pair{1.0, 1e-160},
              std::pair{1e300, 1e-10}}) {
            const auto ard = gpr::Ard::isotropic(length, 1.3);
            const auto kernel = matern ? gpr::Kernel::matern52(ard)
                                       : gpr::Kernel::squaredExponential(ard);
            const Eigen::MatrixXd joint =
                kernel.get()->jointEnergyGradientCrossCovariance(
                    row2(0.0, 0.0), row2(separation, 0.0));
            ASSERT_TRUE(joint.allFinite())
                << (matern ? "matern" : "se") << " at " << separation << "/"
                << length;
            EXPECT_EQ(joint.cwiseAbs().maxCoeff(), 0.0);
        }
    }

    // Away from overflow the blocks keep their scaling in the length:
    // K_EE is invariant under (x, l) -> (s x, s l), K_GE scales as 1/s and
    // K_GG as 1/s^2, here with s = 1e-100 where 1/l^2 alone would overflow.
    for (const bool matern: {false, true}) {
        const auto unit =
            matern ? gpr::Kernel::matern52(gpr::Ard::isotropic(0.9))
                   : gpr::Kernel::squaredExponential(gpr::Ard::isotropic(0.9));
        const double s = 1e-100;
        const auto tiny =
            matern
                ? gpr::Kernel::matern52(gpr::Ard::isotropic(0.9 * s))
                : gpr::Kernel::squaredExponential(gpr::Ard::isotropic(0.9 * s));
        const Eigen::MatrixXd a = row2(0.4, -0.7);
        const Eigen::MatrixXd b = row2(-1.1, 0.6);
        for (Eigen::Index lc = -1; lc < 2; ++lc) {
            for (Eigen::Index rc = -1; rc < 2; ++rc) {
                const double reference =
                    unit.get()->covarianceBlock(a, b, lc, rc)(0, 0);
                const double powers =
                    (lc >= 0 ? 1.0 / s : 1.0) * (rc >= 0 ? 1.0 / s : 1.0);
                const double scaled =
                    tiny.get()->covarianceBlock(s * a, s * b, lc, rc)(0, 0);
                ASSERT_TRUE(std::isfinite(scaled));
                EXPECT_NEAR(scaled / powers, reference,
                            gammaBound(64) * std::abs(reference))
                    << "channels " << lc << "," << rc;
            }
        }
    }
}
