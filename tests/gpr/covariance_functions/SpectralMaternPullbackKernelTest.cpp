// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/covariance_functions/Matern52.h"
#include "../../../gpr/covariance_functions/RgdescPullbackChart.h"
#include "../../../gpr/covariance_functions/SpectralMaternPullbackKernel.h"

namespace {

/// Smooth nonlinear rank-deficient descriptor chart on R^3 -> R^2:
/// Phi(x) = [r^2, sin(x0) + 0.5*x1^2] so ker(DPhi) is non-trivial everywhere.
class NonlinearRankDeficientChart final
    : public gpr::geometry::CoordinateChart {
public:
    NonlinearRankDeficientChart()
        : anchor_(Eigen::Vector3d(0.4, -0.3, 0.7)),
          basis_(Eigen::MatrixXd::Identity(3, 2)),
          projector_(basis_ * basis_.transpose())
    {
    }

    [[nodiscard]] Eigen::Index rank() const noexcept override
    {
        return 2;
    }
    [[nodiscard]] const Eigen::VectorXd& anchor() const noexcept override
    {
        return anchor_;
    }
    [[nodiscard]] const Eigen::MatrixXd& tangentBasis() const noexcept override
    {
        return basis_;
    }
    [[nodiscard]] const Eigen::MatrixXd& tangentProjector()
        const noexcept override
    {
        return projector_;
    }
    [[nodiscard]] Eigen::VectorXd coordinates(
        const Eigen::VectorXd& cartesian) const override
    {
        Eigen::VectorXd z(2);
        z(0) = cartesian.squaredNorm();
        z(1) = std::sin(cartesian(0)) + 0.5 * cartesian(1) * cartesian(1);
        return z;
    }
    [[nodiscard]] Eigen::MatrixXd jacobian(
        const Eigen::VectorXd& cartesian) const override
    {
        Eigen::MatrixXd j(2, 3);
        j(0, 0) = 2.0 * cartesian(0);
        j(0, 1) = 2.0 * cartesian(1);
        j(0, 2) = 2.0 * cartesian(2);
        j(1, 0) = std::cos(cartesian(0));
        j(1, 1) = cartesian(1);
        j(1, 2) = 0.0;
        return j;
    }

private:
    Eigen::VectorXd anchor_;
    Eigen::MatrixXd basis_;
    Eigen::MatrixXd projector_;
};

/// Smooth nonlinear polynomial + trigonometric chart R^3 -> R^3 providing
/// exact analytic directional Jacobians:
///   Phi(x) = [x0^2 + 0.5*x1*x2,
///             sin(x0) + cos(x1) + 0.3*x2^2,
///             x0*x1 + sin(x2)].
class AnalyticNonlinearChart final : public gpr::geometry::CoordinateChart {
public:
    AnalyticNonlinearChart()
        : anchor_(Eigen::Vector3d(0.45, -0.35, 0.65)),
          basis_(Eigen::MatrixXd::Identity(3, 3)),
          projector_(Eigen::MatrixXd::Identity(3, 3))
    {
    }

    [[nodiscard]] Eigen::Index rank() const noexcept override
    {
        return 3;
    }
    [[nodiscard]] const Eigen::VectorXd& anchor() const noexcept override
    {
        return anchor_;
    }
    [[nodiscard]] const Eigen::MatrixXd& tangentBasis() const noexcept override
    {
        return basis_;
    }
    [[nodiscard]] const Eigen::MatrixXd& tangentProjector()
        const noexcept override
    {
        return projector_;
    }
    [[nodiscard]] Eigen::VectorXd coordinates(
        const Eigen::VectorXd& cartesian) const override
    {
        Eigen::VectorXd z(3);
        z(0) = cartesian(0) * cartesian(0) + 0.5 * cartesian(1) * cartesian(2);
        z(1) = std::sin(cartesian(0)) + std::cos(cartesian(1)) +
               0.3 * cartesian(2) * cartesian(2);
        z(2) = cartesian(0) * cartesian(1) + std::sin(cartesian(2));
        return z;
    }
    [[nodiscard]] Eigen::MatrixXd jacobian(
        const Eigen::VectorXd& cartesian) const override
    {
        Eigen::MatrixXd j(3, 3);
        j(0, 0) = 2.0 * cartesian(0);
        j(0, 1) = 0.5 * cartesian(2);
        j(0, 2) = 0.5 * cartesian(1);
        j(1, 0) = std::cos(cartesian(0));
        j(1, 1) = -std::sin(cartesian(1));
        j(1, 2) = 0.6 * cartesian(2);
        j(2, 0) = cartesian(1);
        j(2, 1) = cartesian(0);
        j(2, 2) = std::cos(cartesian(2));
        return j;
    }
    [[nodiscard]] bool providesDirectionalJacobian() const noexcept override
    {
        return true;
    }
    [[nodiscard]] Eigen::MatrixXd directionalJacobian(
        const Eigen::VectorXd& cartesian,
        const Eigen::VectorXd& direction) const override
    {
        Eigen::MatrixXd dj(3, 3);
        dj(0, 0) = 2.0 * direction(0);
        dj(0, 1) = 0.5 * direction(2);
        dj(0, 2) = 0.5 * direction(1);
        dj(1, 0) = -std::sin(cartesian(0)) * direction(0);
        dj(1, 1) = -std::cos(cartesian(1)) * direction(1);
        dj(1, 2) = 0.6 * direction(2);
        dj(2, 0) = direction(1);
        dj(2, 1) = direction(0);
        dj(2, 2) = -std::sin(cartesian(2)) * direction(2);
        return dj;
    }

private:
    Eigen::VectorXd anchor_;
    Eigen::MatrixXd basis_;
    Eigen::MatrixXd projector_;
};

double adaptiveCentralFdStep(const Eigen::VectorXd& x,
                             const Eigen::VectorXd& direction)
{
    const double eps = std::numeric_limits<double>::epsilon();
    const double x_scale = std::max(1.0, x.lpNorm<Eigen::Infinity>());
    return std::cbrt(eps) * x_scale / direction.norm();
}

/// Instrumenting wrapper counting every coordinate and Jacobian evaluation.
class CountingChart final : public gpr::geometry::CoordinateChart {
public:
    explicit CountingChart(
        std::shared_ptr<const gpr::geometry::CoordinateChart> inner)
        : inner_(std::move(inner))
    {
    }

    void resetCounts() const noexcept
    {
        coord_calls_.store(0, std::memory_order_relaxed);
        jacobian_calls_.store(0, std::memory_order_relaxed);
    }

    [[nodiscard]] std::size_t coordinateCalls() const noexcept
    {
        return coord_calls_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::size_t jacobianCalls() const noexcept
    {
        return jacobian_calls_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] Eigen::Index rank() const noexcept override
    {
        return inner_->rank();
    }
    [[nodiscard]] const Eigen::VectorXd& anchor() const noexcept override
    {
        return inner_->anchor();
    }
    [[nodiscard]] const Eigen::MatrixXd& tangentBasis() const noexcept override
    {
        return inner_->tangentBasis();
    }
    [[nodiscard]] const Eigen::MatrixXd& tangentProjector()
        const noexcept override
    {
        return inner_->tangentProjector();
    }
    [[nodiscard]] Eigen::VectorXd coordinates(
        const Eigen::VectorXd& cartesian) const override
    {
        coord_calls_.fetch_add(1, std::memory_order_relaxed);
        return inner_->coordinates(cartesian);
    }
    [[nodiscard]] Eigen::MatrixXd jacobian(
        const Eigen::VectorXd& cartesian) const override
    {
        jacobian_calls_.fetch_add(1, std::memory_order_relaxed);
        return inner_->jacobian(cartesian);
    }

private:
    std::shared_ptr<const gpr::geometry::CoordinateChart> inner_;
    mutable std::atomic<std::size_t> coord_calls_{0};
    mutable std::atomic<std::size_t> jacobian_calls_{0};
};

std::shared_ptr<const gpr::geometry::AffineCoordinateChart> identityChart3D()
{
    Eigen::VectorXd anchor = Eigen::VectorXd::Zero(3);
    Eigen::MatrixXd constraints(0, 3);
    return std::make_shared<gpr::geometry::AffineCoordinateChart>(anchor,
                                                                  constraints);
}

Eigen::MatrixXd samplePositions3D()
{
    Eigen::MatrixXd pos(4, 3);
    pos << 0.40, -0.30, 0.70, 0.65, 0.10, 0.45, -0.25, 0.55, 0.80, 0.15, -0.60,
        0.20;
    return pos;
}

Eigen::VectorXd sampleTargetsEnergyForce()
{
    Eigen::VectorXd y(16);
    y << 0.85, -0.42, 1.15, -0.18, -0.64, 0.31, 0.72, -0.95, 0.48, -0.53, 0.27,
        0.81, -0.39, 0.66, -0.24, 0.55;
    return y;
}

Eigen::MatrixXd samplePositions3D12()
{
    Eigen::MatrixXd pos(12, 3);
    pos << 0.40, -0.30, 0.70, 0.65, 0.10, 0.45, -0.25, 0.55, 0.80, 0.15, -0.60,
        0.20, -0.70, -0.25, -0.35, 0.50, 0.65, -0.20, -0.45, 0.15, -0.75, 0.25,
        -0.45, -0.55, 0.80, -0.10, 0.10, -0.15, 0.75, -0.15, -0.60, -0.50, 0.50,
        0.05, 0.20, -0.85;
    return pos;
}

/// Smooth conservative PES combining a dominant NonlinearRankDeficientChart
/// pullback potential with a smaller nullspace-sensitive Cartesian term, packed
/// in physical [E; F] observation order (F = -grad E).
Eigen::VectorXd evaluateNonlinearConservativePes(
    const Eigen::MatrixXd& positions, double amplitude,
    double energy_noise_amp = 0.0, double force_noise_amp = 0.0)
{
    const Eigen::Index n = positions.rows();
    const Eigen::Index dim = positions.cols();
    Eigen::VectorXd y((1 + dim) * n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double x0 = positions(i, 0);
        const double x1 = positions(i, 1);
        const double x2 = positions(i, 2);
        const double phi0 = x0 * x0 + x1 * x1 + x2 * x2;
        const double phi1 = std::sin(x0) + 0.5 * x1 * x1;

        const double e_val = amplitude * (1.8 * std::cos(0.9 * phi0) +
                                          1.2 * std::sin(1.1 * phi1) +
                                          0.25 * std::sin(1.4 * x2));
        const double dphi0_coeff = -1.8 * 0.9 * std::sin(0.9 * phi0);
        const double dphi1_coeff = 1.2 * 1.1 * std::cos(1.1 * phi1);
        const double g0 =
            amplitude * (dphi0_coeff * 2.0 * x0 + dphi1_coeff * std::cos(x0));
        const double g1 =
            amplitude * (dphi0_coeff * 2.0 * x1 + dphi1_coeff * x1);
        const double g2 = amplitude * (dphi0_coeff * 2.0 * x2 +
                                       0.25 * 1.4 * std::cos(1.4 * x2));

        const double e_noise =
            energy_noise_amp * std::sin(3.7 * static_cast<double>(i + 1));
        y(i) = e_val + e_noise;
        const double g_vec[3] = {g0, g1, g2};
        for (Eigen::Index d = 0; d < dim; ++d) {
            const Eigen::Index row = (1 + d) * n + i;
            const double f_noise =
                force_noise_amp * std::cos(2.9 * static_cast<double>(row + 1));
            y(row) = -g_vec[d] + f_noise;
        }
    }
    return y;
}

}  // namespace

TEST(SpectralMaternPullbackKernelTest, MatchesMatern52WhenUnscaledAndNoResidual)
{
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const Eigen::MatrixXd pos = samplePositions3D();

    gpr::SpectralMaternPullbackKernel::Config cfg;
    cfg.magnitude_variance = 1.9;
    cfg.length_scale = 0.85;
    cfg.smoothness = gpr::SpectralMaternPullbackKernel::Smoothness::Matern52;
    cfg.chart_scale = 1.0;
    cfg.residual_variance = 0.0;

    const gpr::SpectralMaternPullbackKernel spectral(chart, cfg);
    const gpr::Matern52 ref(chart, cfg.magnitude_variance, cfg.length_scale);

    const Eigen::MatrixXd k_spec = spectral.jointEnergyGradientCovariance(pos);
    const Eigen::MatrixXd k_ref = ref.jointEnergyGradientCovariance(pos);
    EXPECT_TRUE(k_spec.isApprox(k_ref, 1.0e-12));
}

TEST(SpectralMaternPullbackKernelTest,
     JointTensorsAreSymmetricPsdAndNullspaceResidualRestoresFullRank)
{
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const Eigen::MatrixXd pos = samplePositions3D();

    // Pure pullback on rank-2 chart in R^3 has singular single-point force
    // block
    gpr::SpectralMaternPullbackKernel::Config pure_cfg;
    pure_cfg.magnitude_variance = 2.0;
    pure_cfg.length_scale = 0.75;
    pure_cfg.smoothness =
        gpr::SpectralMaternPullbackKernel::Smoothness::Matern72;
    pure_cfg.residual_variance = 0.0;

    const gpr::SpectralMaternPullbackKernel pure_kernel(chart, pure_cfg);
    const Eigen::MatrixXd g_pure =
        pure_kernel.localGradientMetric(pos.row(0).transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_pure(g_pure);
    ASSERT_EQ(es_pure.info(), Eigen::Success);
    EXPECT_NEAR(es_pure.eigenvalues()(0), 0.0, 1.0e-12);
    EXPECT_GT(es_pure.eigenvalues()(1), 1.0e-4);

    // Adding nullspace-completing residual makes the local metric & full Gram
    // SPD
    gpr::SpectralMaternPullbackKernel::Config reg_cfg = pure_cfg;
    reg_cfg.residual_variance = 0.15;
    reg_cfg.residual_length_scale = 1.2;

    const gpr::SpectralMaternPullbackKernel reg_kernel(chart, reg_cfg);
    const Eigen::MatrixXd g_reg =
        reg_kernel.localGradientMetric(pos.row(0).transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_reg(g_reg);
    ASSERT_EQ(es_reg.info(), Eigen::Success);
    EXPECT_GT(es_reg.eigenvalues()(0), 0.1);
    EXPECT_GT(reg_kernel.effectiveMetricRegularization(), 0.0);

    // Full joint [E; G] covariance is symmetric strictly positive definite
    const Eigen::MatrixXd k_joint =
        reg_kernel.jointEnergyGradientCovariance(pos);
    EXPECT_TRUE(k_joint.isApprox(k_joint.transpose(), 1.0e-12));
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_joint(k_joint);
    ASSERT_EQ(es_joint.info(), Eigen::Success);
    EXPECT_GT(es_joint.eigenvalues()(0), 1.0e-6);

    // Physical [E; F] tensor matches sign flip of E-G / G-E blocks
    const Eigen::MatrixXd k_ef = reg_kernel.jointEnergyForceCovariance(pos);
    EXPECT_TRUE(k_ef.isApprox(k_ef.transpose(), 1.0e-12));
    EXPECT_TRUE(k_ef.topLeftCorner(4, 4).isApprox(k_joint.topLeftCorner(4, 4)));
    EXPECT_TRUE(
        k_ef.topRightCorner(4, 12).isApprox(-k_joint.topRightCorner(4, 12)));
}

TEST(SpectralMaternPullbackKernelTest,
     DifferentialBlocksMatchCartesianFiniteDifferences)
{
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const Eigen::MatrixXd left = samplePositions3D().topRows(2);
    const Eigen::MatrixXd right = samplePositions3D().bottomRows(2);
    const double h = 1.0e-6;

    for (const auto smooth:
         {gpr::SpectralMaternPullbackKernel::Smoothness::Matern52,
          gpr::SpectralMaternPullbackKernel::Smoothness::Matern72}) {
        gpr::SpectralMaternPullbackKernel::Config cfg;
        cfg.magnitude_variance = 1.6;
        cfg.length_scale = 0.9;
        cfg.smoothness = smooth;
        cfg.residual_variance = 0.2;
        cfg.residual_length_scale = 1.1;
        const gpr::SpectralMaternPullbackKernel kernel(chart, cfg);

        for (Eigen::Index d = 0; d < 3; ++d) {
            Eigen::MatrixXd rp = right;
            Eigen::MatrixXd rm = right;
            rp.col(d).array() += h;
            rm.col(d).array() -= h;
            const Eigen::MatrixXd fd_eg =
                (kernel.covarianceBlock(left, rp, -1, -1) -
                 kernel.covarianceBlock(left, rm, -1, -1)) /
                (2.0 * h);
            EXPECT_TRUE(kernel.covarianceBlock(left, right, -1, d)
                            .isApprox(fd_eg, 1.0e-6));

            for (Eigen::Index d2 = 0; d2 < 3; ++d2) {
                Eigen::MatrixXd lp = left;
                Eigen::MatrixXd lm = left;
                lp.col(d2).array() += h;
                lm.col(d2).array() -= h;
                const Eigen::MatrixXd fd_gg =
                    (kernel.covarianceBlock(lp, right, -1, d) -
                     kernel.covarianceBlock(lm, right, -1, d)) /
                    (2.0 * h);
                EXPECT_TRUE(kernel.covarianceBlock(left, right, d2, d)
                                .isApprox(fd_gg, 1.0e-6));
            }
        }
    }
}

TEST(SpectralMaternPullbackKernelTest,
     ExactLogHyperparameterDerivativesMatchFiniteDifferences)
{
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const Eigen::MatrixXd pos = samplePositions3D();
    const double eps = 1.0e-6;

    for (const auto smooth:
         {gpr::SpectralMaternPullbackKernel::Smoothness::Matern52,
          gpr::SpectralMaternPullbackKernel::Smoothness::Matern72}) {
        gpr::SpectralMaternPullbackKernel::Config cfg;
        cfg.magnitude_variance = 1.8;
        cfg.length_scale = 0.72;
        cfg.smoothness = smooth;
        cfg.residual_variance = 0.12;
        cfg.residual_length_scale = 1.3;

        gpr::SpectralMaternPullbackKernel kernel(chart, cfg);

        // 1. dK / d(log sigma_f^2)
        kernel.setDerivative(gpr::SpectralMaternPullbackKernel::Derivative::
                                 LogMagnitudeVariance);
        const Eigen::MatrixXd dk_dlogsf2 =
            kernel.jointEnergyGradientCovariance(pos);

        gpr::SpectralMaternPullbackKernel kp(chart, cfg);
        gpr::SpectralMaternPullbackKernel km(chart, cfg);
        kp.setMagnitudeVariance(cfg.magnitude_variance * std::exp(eps));
        km.setMagnitudeVariance(cfg.magnitude_variance * std::exp(-eps));
        const Eigen::MatrixXd fd_sf2 = (kp.jointEnergyGradientCovariance(pos) -
                                        km.jointEnergyGradientCovariance(pos)) /
                                       (2.0 * eps);
        EXPECT_TRUE(dk_dlogsf2.isApprox(fd_sf2, 1.0e-6));

        // 2. dK / d(log ell) across ALL [E; G] blocks including diagonal q = 0!
        kernel.setDerivative(
            gpr::SpectralMaternPullbackKernel::Derivative::LogLengthScale);
        const Eigen::MatrixXd dk_dlogl =
            kernel.jointEnergyGradientCovariance(pos);

        gpr::SpectralMaternPullbackKernel lp(chart, cfg);
        gpr::SpectralMaternPullbackKernel lm(chart, cfg);
        lp.setLengthScale(cfg.length_scale * std::exp(eps));
        lm.setLengthScale(cfg.length_scale * std::exp(-eps));
        const Eigen::MatrixXd fd_l = (lp.jointEnergyGradientCovariance(pos) -
                                      lm.jointEnergyGradientCovariance(pos)) /
                                     (2.0 * eps);
        EXPECT_TRUE(dk_dlogl.isApprox(fd_l, 1.0e-6));

        // 3. dK / d(log sigma_perp^2)
        kernel.setDerivative(
            gpr::SpectralMaternPullbackKernel::Derivative::LogResidualVariance);
        const Eigen::MatrixXd dk_dlogrsf2 =
            kernel.jointEnergyGradientCovariance(pos);

        gpr::SpectralMaternPullbackKernel rp(chart, cfg);
        gpr::SpectralMaternPullbackKernel rm(chart, cfg);
        rp.setResidualVariance(cfg.residual_variance * std::exp(eps));
        rm.setResidualVariance(cfg.residual_variance * std::exp(-eps));
        const Eigen::MatrixXd fd_rsf2 =
            (rp.jointEnergyGradientCovariance(pos) -
             rm.jointEnergyGradientCovariance(pos)) /
            (2.0 * eps);
        EXPECT_TRUE(dk_dlogrsf2.isApprox(fd_rsf2, 1.0e-6));
        EXPECT_TRUE(kernel.energyDiagonal(pos).isApprox(
            Eigen::VectorXd::Constant(pos.rows(), cfg.residual_variance),
            1.0e-12));

        // 4. dK / d(log ell_perp)
        kernel.setDerivative(gpr::SpectralMaternPullbackKernel::Derivative::
                                 LogResidualLengthScale);
        const Eigen::MatrixXd dk_dlogrl =
            kernel.jointEnergyGradientCovariance(pos);

        gpr::SpectralMaternPullbackKernel rlp(chart, cfg);
        gpr::SpectralMaternPullbackKernel rlm(chart, cfg);
        rlp.setResidualLengthScale(cfg.residual_length_scale * std::exp(eps));
        rlm.setResidualLengthScale(cfg.residual_length_scale * std::exp(-eps));
        const Eigen::MatrixXd fd_rl = (rlp.jointEnergyGradientCovariance(pos) -
                                       rlm.jointEnergyGradientCovariance(pos)) /
                                      (2.0 * eps);
        EXPECT_TRUE(dk_dlogrl.isApprox(fd_rl, 1.0e-6));
        EXPECT_TRUE(kernel.energyDiagonal(pos).isZero(1.0e-12));

        // 5. Vectorized joint cross-covariance matches scalar covarianceBlock
        //    across all 5 derivative modes.
        const Eigen::MatrixXd left = pos.topRows(2);
        const Eigen::MatrixXd right = pos.bottomRows(2);
        for (const auto mode:
             {gpr::SpectralMaternPullbackKernel::Derivative::Value,
              gpr::SpectralMaternPullbackKernel::Derivative::
                  LogMagnitudeVariance,
              gpr::SpectralMaternPullbackKernel::Derivative::LogLengthScale,
              gpr::SpectralMaternPullbackKernel::Derivative::
                  LogResidualVariance,
              gpr::SpectralMaternPullbackKernel::Derivative::
                  LogResidualLengthScale}) {
            kernel.setDerivative(mode);
            const Eigen::MatrixXd joint =
                kernel.jointEnergyGradientCrossCovariance(left, right);
            for (Eigen::Index lc = 0; lc < 4; ++lc) {
                for (Eigen::Index rc = 0; rc < 4; ++rc) {
                    const Eigen::MatrixXd scalar =
                        kernel.covarianceBlock(left, right, lc - 1, rc - 1);
                    EXPECT_TRUE(joint.block(lc * 2, rc * 2, 2, 2)
                                    .isApprox(scalar, 1.0e-12));
                }
            }
        }
    }
}

TEST(SpectralMaternPullbackKernelTest, OasResidualVarianceIsPositiveAndFinite)
{
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const double v52 = gpr::SpectralMaternPullbackKernel::oasResidualVariance(
        *chart, 2.0, 0.8, 1.2,
        gpr::SpectralMaternPullbackKernel::Smoothness::Matern52, 2);
    const double v72 = gpr::SpectralMaternPullbackKernel::oasResidualVariance(
        *chart, 2.0, 0.8, 1.2,
        gpr::SpectralMaternPullbackKernel::Smoothness::Matern72, 2);
    EXPECT_TRUE(std::isfinite(v52) && v52 > 0.0);
    EXPECT_TRUE(std::isfinite(v72) && v72 > 0.0);
    // Scaling magnitude_variance by 3 scales OAS residual variance by 3
    // exactly.
    const double v52_3x =
        gpr::SpectralMaternPullbackKernel::oasResidualVariance(
            *chart, 6.0, 0.8, 1.2,
            gpr::SpectralMaternPullbackKernel::Smoothness::Matern52, 2);
    EXPECT_NEAR(v52_3x, 3.0 * v52, 1.0e-12 * v52_3x);
}

TEST(SpectralMaternPullbackKernelTest,
     BochnerStudentTRandomFourierFeaturesConvergeToExactJointCovariance)
{
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const Eigen::MatrixXd pos = samplePositions3D().topRows(3);

    for (const auto smooth:
         {gpr::SpectralMaternPullbackKernel::Smoothness::Matern52,
          gpr::SpectralMaternPullbackKernel::Smoothness::Matern72}) {
        gpr::SpectralMaternPullbackKernel::Config cfg;
        cfg.magnitude_variance = 1.5;
        cfg.length_scale = 0.85;
        cfg.smoothness = smooth;
        cfg.residual_variance = 0.25;
        cfg.residual_length_scale = 1.0;

        const gpr::SpectralMaternPullbackKernel kernel(chart, cfg);
        const Eigen::MatrixXd k_exact =
            kernel.jointEnergyGradientCovariance(pos);

        const Eigen::MatrixXd psi_coarse =
            kernel.spectralFeatureMatrix(pos, 512, 12345);
        const Eigen::MatrixXd psi_fine =
            kernel.spectralFeatureMatrix(pos, 16384, 12345);

        const double err_coarse =
            (psi_coarse * psi_coarse.transpose() - k_exact).norm() /
            k_exact.norm();
        const double err_fine =
            (psi_fine * psi_fine.transpose() - k_exact).norm() / k_exact.norm();

        EXPECT_LT(err_fine, 0.035);
        EXPECT_LT(err_fine, err_coarse);
    }
}

TEST(SpectralMaternPullbackKernelTest, RejectsInvalidConfigurationAndChannels)
{
    const auto chart = identityChart3D();
    gpr::SpectralMaternPullbackKernel::Config bad;
    bad.magnitude_variance = 0.0;
    EXPECT_THROW(gpr::SpectralMaternPullbackKernel(chart, bad),
                 std::invalid_argument);

    bad = gpr::SpectralMaternPullbackKernel::Config{};
    bad.length_scale = -1.0;
    EXPECT_THROW(gpr::SpectralMaternPullbackKernel(chart, bad),
                 std::invalid_argument);

    bad = gpr::SpectralMaternPullbackKernel::Config{};
    bad.residual_variance = -0.1;
    EXPECT_THROW(gpr::SpectralMaternPullbackKernel(chart, bad),
                 std::invalid_argument);

    const gpr::SpectralMaternPullbackKernel ok(
        chart, gpr::SpectralMaternPullbackKernel::Config{});
    Eigen::MatrixXd p = Eigen::MatrixXd::Zero(1, 3);
    EXPECT_THROW((void)ok.covarianceBlock(p, p, -2, 0), std::invalid_argument);
    EXPECT_THROW((void)ok.covarianceBlock(p, p, 0, 3), std::invalid_argument);
    EXPECT_THROW((void)ok.spectralFeatureMatrix(p, 0), std::invalid_argument);
}

TEST(SpectralMaternPullbackKernelTest,
     PreparedJointEvaluatesChartOnceAndZeroTimesAcrossHyperparameterSweeps)
{
    const auto base_chart = std::make_shared<NonlinearRankDeficientChart>();
    const auto counting_chart = std::make_shared<CountingChart>(base_chart);
    const Eigen::MatrixXd pos = samplePositions3D();
    const Eigen::VectorXd targets = sampleTargetsEnergyForce();

    gpr::SpectralMaternPullbackKernel::Config cfg;
    cfg.magnitude_variance = 1.6;
    cfg.length_scale = 0.85;
    cfg.smoothness = gpr::SpectralMaternPullbackKernel::Smoothness::Matern52;
    cfg.residual_variance = 0.14;
    cfg.residual_length_scale = 1.1;

    const gpr::SpectralMaternPullbackKernel kernel(counting_chart, cfg);
    // Construction evaluates anchor Jacobian once for scale/OAS calibration.
    EXPECT_EQ(counting_chart->coordinateCalls(), 0U);
    EXPECT_EQ(counting_chart->jacobianCalls(), 1U);

    counting_chart->resetCounts();
    const auto prepared = kernel.prepareJoint(pos);

    ASSERT_TRUE(prepared.valid());
    EXPECT_EQ(prepared.n, pos.rows());
    EXPECT_EQ(prepared.dim, pos.cols());
    EXPECT_EQ(prepared.chart_dim, base_chart->rank());
    EXPECT_DOUBLE_EQ(prepared.chart_scale, kernel.chartScale());
    EXPECT_GT(prepared.anchor_oas_residual, 0.0);
    EXPECT_EQ(prepared.pairs.size(),
              static_cast<std::size_t>(pos.rows()) *
                  static_cast<std::size_t>(pos.rows() + 1) / 2U);
    // prepareJoint evaluates coordinates and jacobian exactly n times.
    EXPECT_EQ(counting_chart->coordinateCalls(),
              static_cast<std::size_t>(pos.rows()));
    EXPECT_EQ(counting_chart->jacobianCalls(),
              static_cast<std::size_t>(pos.rows()));

    // Repeated hyperparameter sweeps via withHyperparameters make ZERO extra
    // chart evaluations across fused covariance, single covariance, OAS, and
    // analytical NLML calls.
    const double sf2_grid[] = {0.7, 1.9, 3.4};
    const double ell_grid[] = {0.45, 0.95, 1.8};
    const double rsf2_grid[] = {0.0, 0.08, 0.25};
    const double rell_grid[] = {0.6, 1.25, 2.1};

    for (std::size_t idx = 0; idx < 3U; ++idx) {
        const auto swept = kernel.withHyperparameters(
            sf2_grid[idx], ell_grid[idx], rsf2_grid[idx], rell_grid[idx]);
        EXPECT_DOUBLE_EQ(swept.chartScale(), kernel.chartScale());

        const auto fused =
            swept.jointEnergyForceCovarianceAndDerivatives(prepared);
        EXPECT_EQ(fused.value.rows(), (1 + pos.cols()) * pos.rows());
        EXPECT_EQ(fused.d_log_sf2.rows(), fused.value.rows());
        EXPECT_EQ(fused.d_log_ell.rows(), fused.value.rows());
        EXPECT_EQ(fused.d_log_residual_sf2.rows(), fused.value.rows());
        EXPECT_EQ(fused.d_log_residual_ell.rows(), fused.value.rows());

        const Eigen::MatrixXd k_eg =
            swept.jointEnergyGradientCovariance(prepared);
        const Eigen::MatrixXd k_ef = swept.jointEnergyForceCovariance(prepared);
        EXPECT_EQ(k_eg.rows(), fused.value.rows());
        EXPECT_EQ(k_ef.rows(), fused.value.rows());

        const auto nlml =
            swept.evaluateNlmlAndGradient(prepared, targets, 1.0e-3, 2.0e-3);
        EXPECT_TRUE(nlml.spd);
        EXPECT_TRUE(std::isfinite(nlml.nlml));
        EXPECT_TRUE(nlml.grad.allFinite());

        const double oas_cached =
            gpr::SpectralMaternPullbackKernel::oasResidualVariance(
                prepared, sf2_grid[idx], ell_grid[idx], rell_grid[idx],
                swept.smoothness());
        EXPECT_TRUE(std::isfinite(oas_cached) && oas_cached > 0.0);
    }

    EXPECT_EQ(counting_chart->coordinateCalls(),
              static_cast<std::size_t>(pos.rows()));
    EXPECT_EQ(counting_chart->jacobianCalls(),
              static_cast<std::size_t>(pos.rows()));

    // Mismatched chart_scale or invalid prepared cache must throw
    // std::invalid_argument.
    gpr::SpectralMaternPullbackKernel::Config mismatch_cfg = cfg;
    mismatch_cfg.chart_scale = kernel.chartScale() * 2.0;
    const gpr::SpectralMaternPullbackKernel mismatched_kernel(base_chart,
                                                              mismatch_cfg);
    EXPECT_THROW(
        (void)mismatched_kernel.jointEnergyGradientCovariance(prepared),
        std::invalid_argument);
    EXPECT_THROW((void)mismatched_kernel.jointEnergyForceCovariance(prepared),
                 std::invalid_argument);
    EXPECT_THROW(
        (void)mismatched_kernel.jointEnergyForceCovarianceAndDerivatives(
            prepared),
        std::invalid_argument);
    EXPECT_THROW((void)mismatched_kernel.evaluateNlmlAndGradient(
                     prepared, targets, 1.0e-3, 2.0e-3),
                 std::invalid_argument);

    const gpr::SpectralMaternPullbackKernel::PreparedPullbackJoint empty_cache;
    EXPECT_FALSE(empty_cache.valid());
    EXPECT_THROW((void)kernel.jointEnergyForceCovariance(empty_cache),
                 std::invalid_argument);
    EXPECT_THROW(
        (void)kernel.jointEnergyForceCovarianceAndDerivatives(empty_cache),
        std::invalid_argument);

    // Zero-row position matrix prepares cleanly and evaluates to 0x0.
    const Eigen::MatrixXd zero_pos(0, 3);
    const auto prepared_zero = kernel.prepareJoint(zero_pos);
    EXPECT_TRUE(prepared_zero.valid());
    EXPECT_EQ(kernel.jointEnergyForceCovariance(prepared_zero).rows(), 0);
    const auto nlml_zero = kernel.evaluateNlmlAndGradient(
        prepared_zero, Eigen::VectorXd(0), 1.0e-3, 1.0e-3);
    EXPECT_TRUE(nlml_zero.spd);
    EXPECT_DOUBLE_EQ(nlml_zero.nlml, 0.0);
    EXPECT_TRUE(nlml_zero.grad.isZero(0.0));
}

TEST(SpectralMaternPullbackKernelTest,
     PreparedAndFusedAssemblyMatchUncachedAcrossAllDerivativesAndSmoothness)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const Eigen::MatrixXd pos = samplePositions3D();

    for (const auto smooth:
         {Kernel::Smoothness::Matern52, Kernel::Smoothness::Matern72}) {
        for (const double residual_var: {0.17, 0.0}) {
            Kernel::Config cfg;
            cfg.magnitude_variance = 1.85;
            cfg.length_scale = 0.74;
            cfg.smoothness = smooth;
            cfg.residual_variance = residual_var;
            cfg.residual_length_scale = 1.22;

            Kernel kernel(chart, cfg);
            const auto prepared = kernel.prepareJoint(pos);
            const auto fused =
                kernel.jointEnergyForceCovarianceAndDerivatives(prepared);

            // Set stateful derivative_ to a non-Value mode to verify cached
            // methods default to Derivative::None (Value) independently.
            kernel.setDerivative(Kernel::Derivative::LogLengthScale);

            const Kernel::Derivative modes[] = {
                Kernel::Derivative::None,
                Kernel::Derivative::LogMagnitudeVariance,
                Kernel::Derivative::LogLengthScale,
                Kernel::Derivative::LogResidualVariance,
                Kernel::Derivative::LogResidualLengthScale,
            };
            const Eigen::MatrixXd* fused_ptrs[] = {
                &fused.value,
                &fused.d_log_sf2,
                &fused.d_log_ell,
                &fused.d_log_residual_sf2,
                &fused.d_log_residual_ell,
            };

            for (std::size_t k = 0; k < 5U; ++k) {
                Kernel uncached(chart, cfg);
                uncached.setDerivative(modes[k]);
                const Eigen::MatrixXd k_eg_uncached =
                    uncached.jointEnergyGradientCovariance(pos);
                const Eigen::MatrixXd k_ef_uncached =
                    uncached.jointEnergyForceCovariance(pos);

                const Eigen::MatrixXd k_eg_cached =
                    (k == 0U) ? kernel.jointEnergyGradientCovariance(prepared)
                              : kernel.jointEnergyGradientCovariance(prepared,
                                                                     modes[k]);
                const Eigen::MatrixXd k_ef_cached =
                    (k == 0U)
                        ? kernel.jointEnergyForceCovariance(prepared)
                        : kernel.jointEnergyForceCovariance(prepared, modes[k]);

                EXPECT_LT((k_eg_cached - k_eg_uncached).cwiseAbs().maxCoeff(),
                          1.0e-13);
                EXPECT_LT((k_ef_cached - k_ef_uncached).cwiseAbs().maxCoeff(),
                          1.0e-13);
                EXPECT_LT(
                    (*fused_ptrs[k] - k_ef_uncached).cwiseAbs().maxCoeff(),
                    1.0e-13);

                EXPECT_LT((k_eg_cached - k_eg_cached.transpose())
                              .cwiseAbs()
                              .maxCoeff(),
                          1.0e-14);
                EXPECT_LT((k_ef_cached - k_ef_cached.transpose())
                              .cwiseAbs()
                              .maxCoeff(),
                          1.0e-14);
                EXPECT_LT((*fused_ptrs[k] - fused_ptrs[k]->transpose())
                              .cwiseAbs()
                              .maxCoeff(),
                          1.0e-14);
            }
        }
    }
}

TEST(SpectralMaternPullbackKernelTest,
     EvaluateNlmlAndGradientMatchesCentralFiniteDifferences)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const Eigen::MatrixXd pos = samplePositions3D();
    const Eigen::VectorXd y = sampleTargetsEnergyForce();
    const double energy_noise_var = 2.5e-3;
    const double force_noise_var = 6.0e-3;

    for (const auto smooth:
         {Kernel::Smoothness::Matern52, Kernel::Smoothness::Matern72}) {
        Kernel::Config cfg;
        cfg.magnitude_variance = 1.75;
        cfg.length_scale = 0.82;
        cfg.smoothness = smooth;
        cfg.residual_variance = 0.19;
        cfg.residual_length_scale = 1.15;

        const Kernel kernel(chart, cfg);
        const auto prepared = kernel.prepareJoint(pos);
        const auto eval = kernel.evaluateNlmlAndGradient(
            prepared, y, energy_noise_var, force_noise_var);

        ASSERT_TRUE(eval.spd);
        EXPECT_TRUE(std::isfinite(eval.nlml));
        EXPECT_TRUE(std::isfinite(eval.log_det));
        EXPECT_TRUE(eval.grad.allFinite());

        // Cross-check exact NLML value against independent Eigen LLT solve.
        Eigen::MatrixXd k_ref = kernel.jointEnergyForceCovariance(pos);
        k_ref.diagonal().head(pos.rows()).array() += energy_noise_var;
        k_ref.diagonal().tail(y.size() - pos.rows()).array() += force_noise_var;
        const Eigen::LLT<Eigen::MatrixXd> llt_ref(k_ref);
        ASSERT_EQ(llt_ref.info(), Eigen::Success);
        const double log_det_ref =
            2.0 * llt_ref.matrixLLT().diagonal().array().log().sum();
        const double nlml_ref =
            0.5 * (y.dot(llt_ref.solve(y)) + log_det_ref +
                   static_cast<double>(y.size()) *
                       std::log(2.0 * std::numbers::pi_v<double>));
        EXPECT_NEAR(eval.log_det, log_det_ref, 1.0e-12);
        EXPECT_NEAR(eval.nlml, nlml_ref, 1.0e-12);

        // 4th-order Richardson-extrapolated central finite differences wrt
        // (log_sf2, log_ell, log_rsf2, log_rell) eliminate O(eps^2) truncation
        // on the stiff Cholesky data-fit term while avoiding 1/eps roundoff.
        const auto eval_at = [&](double sf2, double ell, double rsf2,
                                 double rell) {
            return kernel.withHyperparameters(sf2, ell, rsf2, rell)
                .evaluateNlmlAndGradient(prepared, y, energy_noise_var,
                                         force_noise_var)
                .nlml;
        };
        const auto richardson_fd = [&](auto&& eval_scaled) {
            const double h = 1.0e-4;
            const double h2 = 0.5 * h;
            const double d_h =
                (eval_scaled(std::exp(h)) - eval_scaled(std::exp(-h))) /
                (2.0 * h);
            const double d_h2 =
                (eval_scaled(std::exp(h2)) - eval_scaled(std::exp(-h2))) /
                (2.0 * h2);
            return (4.0 * d_h2 - d_h) / 3.0;
        };

        const double fd_sf2 = richardson_fd([&](double s) {
            return eval_at(cfg.magnitude_variance * s, cfg.length_scale,
                           cfg.residual_variance, cfg.residual_length_scale);
        });
        const double fd_ell = richardson_fd([&](double s) {
            return eval_at(cfg.magnitude_variance, cfg.length_scale * s,
                           cfg.residual_variance, cfg.residual_length_scale);
        });
        const double fd_rsf2 = richardson_fd([&](double s) {
            return eval_at(cfg.magnitude_variance, cfg.length_scale,
                           cfg.residual_variance * s,
                           cfg.residual_length_scale);
        });
        const double fd_rell = richardson_fd([&](double s) {
            return eval_at(cfg.magnitude_variance, cfg.length_scale,
                           cfg.residual_variance,
                           cfg.residual_length_scale * s);
        });

        EXPECT_NEAR(eval.grad(0), fd_sf2,
                    1.0e-7 * std::max(1.0, std::abs(fd_sf2)));
        EXPECT_NEAR(eval.grad(1), fd_ell,
                    1.0e-7 * std::max(1.0, std::abs(fd_ell)));
        EXPECT_NEAR(eval.grad(2), fd_rsf2,
                    1.0e-7 * std::max(1.0, std::abs(fd_rsf2)));
        EXPECT_NEAR(eval.grad(3), fd_rell,
                    1.0e-7 * std::max(1.0, std::abs(fd_rell)));

        // Zero-residual regime: residual gradients vanish identically and
        // pullback gradients still match Richardson central finite differences.
        const auto no_res =
            kernel.withHyperparameters(cfg.magnitude_variance, cfg.length_scale,
                                       0.0, cfg.residual_length_scale);
        const auto eval_no_res = no_res.evaluateNlmlAndGradient(
            prepared, y, energy_noise_var, force_noise_var);
        ASSERT_TRUE(eval_no_res.spd);
        EXPECT_DOUBLE_EQ(eval_no_res.grad(2), 0.0);
        EXPECT_DOUBLE_EQ(eval_no_res.grad(3), 0.0);
        const double fd_no_res_sf2 = richardson_fd([&](double s) {
            return eval_at(cfg.magnitude_variance * s, cfg.length_scale, 0.0,
                           cfg.residual_length_scale);
        });
        const double fd_no_res_ell = richardson_fd([&](double s) {
            return eval_at(cfg.magnitude_variance, cfg.length_scale * s, 0.0,
                           cfg.residual_length_scale);
        });
        EXPECT_NEAR(eval_no_res.grad(0), fd_no_res_sf2,
                    1.0e-7 * std::max(1.0, std::abs(fd_no_res_sf2)));
        EXPECT_NEAR(eval_no_res.grad(1), fd_no_res_ell,
                    1.0e-7 * std::max(1.0, std::abs(fd_no_res_ell)));
    }

    // Non-SPD detection and input validation.
    Kernel::Config singular_cfg;
    singular_cfg.magnitude_variance = 1.5;
    singular_cfg.length_scale = 0.8;
    singular_cfg.residual_variance = 0.0;
    const Kernel singular_kernel(chart, singular_cfg);
    const auto prepared_sing = singular_kernel.prepareJoint(pos);
    const auto non_spd =
        singular_kernel.evaluateNlmlAndGradient(prepared_sing, y, 0.0, 0.0);
    EXPECT_FALSE(non_spd.spd);
    EXPECT_FALSE(std::isfinite(non_spd.nlml));

    EXPECT_THROW((void)singular_kernel.evaluateNlmlAndGradient(
                     prepared_sing, Eigen::VectorXd::Zero(3), 1.0e-3, 1.0e-3),
                 std::invalid_argument);
    EXPECT_THROW((void)singular_kernel.evaluateNlmlAndGradient(prepared_sing, y,
                                                               -1.0e-3, 1.0e-3),
                 std::invalid_argument);
    EXPECT_THROW((void)singular_kernel.evaluateNlmlAndGradient(prepared_sing, y,
                                                               1.0e-3, -1.0e-3),
                 std::invalid_argument);
    Eigen::VectorXd bad_y = y;
    bad_y(0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)singular_kernel.evaluateNlmlAndGradient(
                     prepared_sing, bad_y, 1.0e-3, 1.0e-3),
                 std::invalid_argument);
}

TEST(SpectralMaternPullbackKernelTest,
     OasResidualInitializationProducesFullRankSpdGramOnRankDeficientChart)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const Eigen::MatrixXd pos = samplePositions3D();
    const Eigen::VectorXd y = sampleTargetsEnergyForce();

    for (const auto smooth:
         {Kernel::Smoothness::Matern52, Kernel::Smoothness::Matern72}) {
        Kernel::Config pure_cfg;
        pure_cfg.magnitude_variance = 2.1;
        pure_cfg.length_scale = 0.85;
        pure_cfg.smoothness = smooth;
        pure_cfg.residual_variance = 0.0;
        pure_cfg.residual_length_scale = 1.15;

        const Kernel pure_kernel(chart, pure_cfg);
        const auto prepared = pure_kernel.prepareJoint(pos);

        // Pure pullback on rank-2 chart in R^3 has an n-dimensional force
        // nullspace (ker(J(x_i)) != {0} at every configuration i).
        const Eigen::MatrixXd k_pure =
            pure_kernel.jointEnergyForceCovariance(prepared);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_pure(k_pure);
        ASSERT_EQ(es_pure.info(), Eigen::Success);
        EXPECT_LE(es_pure.eigenvalues()(0), 1.0e-11);
        EXPECT_LE(es_pure.eigenvalues()(pos.rows() - 1), 1.0e-11);

        // Parameter-free OAS residual initialization matches prepared-cache
        // OAS helper identically and restores a strictly SPD full-rank Gram
        // matrix even with zero observation noise.
        const double oas_var = Kernel::oasResidualVariance(
            *chart, pure_cfg.magnitude_variance, pure_cfg.length_scale,
            pure_cfg.residual_length_scale, smooth);
        const double oas_var_cached = Kernel::oasResidualVariance(
            prepared, pure_cfg.magnitude_variance, pure_cfg.length_scale,
            pure_cfg.residual_length_scale, smooth);
        EXPECT_GT(oas_var, 0.0);
        EXPECT_NEAR(oas_var_cached, oas_var, 1.0e-14 * oas_var);

        const Kernel oas_kernel = pure_kernel.withHyperparameters(
            pure_cfg.magnitude_variance, pure_cfg.length_scale, oas_var,
            pure_cfg.residual_length_scale);
        const Eigen::MatrixXd k_oas_ef =
            oas_kernel.jointEnergyForceCovariance(prepared);
        const Eigen::MatrixXd k_oas_eg =
            oas_kernel.jointEnergyGradientCovariance(prepared);

        EXPECT_TRUE(k_oas_ef.isApprox(k_oas_ef.transpose(), 1.0e-13));
        EXPECT_TRUE(k_oas_eg.isApprox(k_oas_eg.transpose(), 1.0e-13));

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_oas(k_oas_ef);
        ASSERT_EQ(es_oas.info(), Eigen::Success);
        EXPECT_GT(es_oas.eigenvalues()(0), 1.0e-5);

        const Eigen::LLT<Eigen::MatrixXd> llt_oas(k_oas_ef);
        EXPECT_EQ(llt_oas.info(), Eigen::Success);

        const auto nlml_noiseless =
            oas_kernel.evaluateNlmlAndGradient(prepared, y, 0.0, 0.0);
        EXPECT_TRUE(nlml_noiseless.spd);
        EXPECT_TRUE(std::isfinite(nlml_noiseless.nlml));
        EXPECT_TRUE(std::isfinite(nlml_noiseless.log_det));
        EXPECT_TRUE(nlml_noiseless.grad.allFinite());
    }
}

TEST(SpectralMaternPullbackKernelTest,
     LooPredictionsMatchBruteForceLeaveOneOutRefit)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;
    const auto base_chart = std::make_shared<NonlinearRankDeficientChart>();
    const auto counting_chart = std::make_shared<CountingChart>(base_chart);
    const Eigen::MatrixXd pos = samplePositions3D();
    const Eigen::VectorXd y = sampleTargetsEnergyForce();
    const Eigen::Index n = pos.rows();
    const Eigen::Index m = y.size();
    const double energy_noise_var = 2.5e-3;
    const double force_noise_var = 6.0e-3;

    for (const auto smooth:
         {Kernel::Smoothness::Matern52, Kernel::Smoothness::Matern72}) {
        Kernel::Config cfg;
        cfg.magnitude_variance = 1.75;
        cfg.length_scale = 0.82;
        cfg.smoothness = smooth;
        cfg.residual_variance = 0.19;
        cfg.residual_length_scale = 1.15;

        const Kernel kernel(counting_chart, cfg);
        counting_chart->resetCounts();
        const auto prepared = kernel.prepareJoint(pos);
        EXPECT_EQ(counting_chart->coordinateCalls(),
                  static_cast<std::size_t>(n));
        EXPECT_EQ(counting_chart->jacobianCalls(), static_cast<std::size_t>(n));

        const auto loo = kernel.evaluateLooPredictions(
            prepared, y, energy_noise_var, force_noise_var);
        ASSERT_TRUE(loo.valid);
        ASSERT_EQ(loo.loo_mean.size(), m);
        ASSERT_EQ(loo.loo_variance.size(), m);
        EXPECT_TRUE((loo.loo_variance.array() > 0.0).all());
        // Zero extra chart evaluations during closed-form LOO.
        EXPECT_EQ(counting_chart->coordinateCalls(),
                  static_cast<std::size_t>(n));
        EXPECT_EQ(counting_chart->jacobianCalls(), static_cast<std::size_t>(n));

        // Explicit brute-force leave-one-out GP conditioning for every single
        // energy (0..n-1) and force component (n..m-1).
        Eigen::MatrixXd k_y = kernel.jointEnergyForceCovariance(prepared);
        k_y.diagonal().head(n).array() += energy_noise_var;
        k_y.diagonal().tail(m - n).array() += force_noise_var;

        Eigen::VectorXd bf_mean(m);
        Eigen::VectorXd bf_var(m);
        double bf_lpd = 0.0;
        const double log_two_pi = std::log(2.0 * std::numbers::pi_v<double>);

        for (Eigen::Index leave = 0; leave < m; ++leave) {
            Eigen::MatrixXd k_sub(m - 1, m - 1);
            Eigen::VectorXd k_col(m - 1);
            Eigen::VectorXd y_sub(m - 1);
            Eigen::Index r_dst = 0;
            for (Eigen::Index r = 0; r < m; ++r) {
                if (r == leave) {
                    continue;
                }
                k_col(r_dst) = k_y(r, leave);
                y_sub(r_dst) = y(r);
                Eigen::Index c_dst = 0;
                for (Eigen::Index c = 0; c < m; ++c) {
                    if (c == leave) {
                        continue;
                    }
                    k_sub(r_dst, c_dst) = k_y(r, c);
                    ++c_dst;
                }
                ++r_dst;
            }
            const Eigen::LLT<Eigen::MatrixXd> llt_sub(k_sub);
            ASSERT_EQ(llt_sub.info(), Eigen::Success);
            bf_mean(leave) = k_col.dot(llt_sub.solve(y_sub));
            bf_var(leave) = k_y(leave, leave) - k_col.dot(llt_sub.solve(k_col));
            ASSERT_GT(bf_var(leave), 0.0);

            EXPECT_NEAR(loo.loo_mean(leave), bf_mean(leave), 1.0e-10);
            EXPECT_NEAR(loo.loo_variance(leave), bf_var(leave), 1.0e-10);

            const double err = y(leave) - bf_mean(leave);
            bf_lpd += -0.5 * (std::log(bf_var(leave)) + log_two_pi +
                              err * err / bf_var(leave));
        }

        const Eigen::VectorXd bf_err = y - bf_mean;
        const double bf_e_mae = bf_err.head(n).cwiseAbs().mean();
        const double bf_e_rmse =
            std::sqrt(bf_err.head(n).squaredNorm() / static_cast<double>(n));
        const double bf_f_mae = bf_err.tail(m - n).cwiseAbs().mean();
        const double bf_f_rmse = std::sqrt(bf_err.tail(m - n).squaredNorm() /
                                           static_cast<double>(m - n));

        EXPECT_NEAR(loo.energy_mae, bf_e_mae, 1.0e-10);
        EXPECT_NEAR(loo.energy_rmse, bf_e_rmse, 1.0e-10);
        EXPECT_NEAR(loo.force_mae, bf_f_mae, 1.0e-10);
        EXPECT_NEAR(loo.force_rmse, bf_f_rmse, 1.0e-10);
        EXPECT_NEAR(loo.loo_log_predictive_density, bf_lpd, 1.0e-10);

        const auto nlml_ref = kernel.evaluateNlmlAndGradient(
            prepared, y, energy_noise_var, force_noise_var);
        ASSERT_TRUE(nlml_ref.spd);
        EXPECT_NEAR(loo.nlml, nlml_ref.nlml, 1.0e-12);
    }

    // Non-SPD detection, empty cache, and input validation.
    Kernel::Config sing_cfg;
    sing_cfg.residual_variance = 0.0;
    const Kernel sing_kernel(base_chart, sing_cfg);
    const auto prepared_sing = sing_kernel.prepareJoint(pos);
    const auto loo_sing =
        sing_kernel.evaluateLooPredictions(prepared_sing, y, 0.0, 0.0);
    EXPECT_FALSE(loo_sing.valid);

    const auto prepared_zero = sing_kernel.prepareJoint(Eigen::MatrixXd(0, 3));
    const auto loo_zero = sing_kernel.evaluateLooPredictions(
        prepared_zero, Eigen::VectorXd(0), 1.0e-3, 1.0e-3);
    EXPECT_TRUE(loo_zero.valid);
    EXPECT_EQ(loo_zero.loo_mean.size(), 0);
    EXPECT_DOUBLE_EQ(loo_zero.nlml, 0.0);

    EXPECT_THROW((void)sing_kernel.evaluateLooPredictions(
                     prepared_sing, Eigen::VectorXd::Zero(3), 1.0e-3, 1.0e-3),
                 std::invalid_argument);
    EXPECT_THROW((void)sing_kernel.evaluateLooPredictions(prepared_sing, y,
                                                          -1.0e-3, 1.0e-3),
                 std::invalid_argument);
    EXPECT_THROW((void)sing_kernel.evaluateLooPredictions(prepared_sing, y,
                                                          1.0e-3, -1.0e-3),
                 std::invalid_argument);
}

TEST(SpectralMaternPullbackKernelTest,
     EvaluateGeometryFoldsMatchesPermutedLongDoubleOracleAndHandlesEdgeCases)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;
    using MatLD = Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;
    using VecLD = Eigen::Matrix<long double, Eigen::Dynamic, 1>;

    const auto base_chart = std::make_shared<NonlinearRankDeficientChart>();
    const auto counting_chart = std::make_shared<CountingChart>(base_chart);
    const Eigen::MatrixXd pos = samplePositions3D12();
    const Eigen::Index n = pos.rows();
    const Eigen::Index dim = pos.cols();
    const Eigen::Index channels = 1 + dim;
    const Eigen::Index m = n * channels;
    const Eigen::VectorXd y = evaluateNonlinearConservativePes(pos, 1.0);
    const double log_two_pi = std::log(2.0 * std::numbers::pi_v<double>);

    std::vector<std::vector<Eigen::Index>> groups;
    for (Eigen::Index i = 0; i < n; ++i) {
        groups.push_back({i});
    }
    for (Eigen::Index i = 1; i + 1 < n; ++i) {
        groups.push_back({i - 1, i, i + 1});
    }

    for (const auto smooth:
         {Kernel::Smoothness::Matern52, Kernel::Smoothness::Matern72}) {
        Kernel::Config cfg;
        cfg.magnitude_variance = 1.75;
        cfg.length_scale = 0.82;
        cfg.smoothness = smooth;
        cfg.residual_variance = 0.19;
        cfg.residual_length_scale = 1.15;

        const Kernel kernel(counting_chart, cfg);
        counting_chart->resetCounts();
        const auto prepared = kernel.prepareJoint(pos);
        EXPECT_EQ(counting_chart->coordinateCalls(),
                  static_cast<std::size_t>(n));
        EXPECT_EQ(counting_chart->jacobianCalls(), static_cast<std::size_t>(n));

        for (const double noise_scale: {0.01, 1.0, 100.0}) {
            const double evar = noise_scale * 1.0e-4;
            const double fvar = noise_scale * 2.0e-4;
            const auto folds =
                kernel.evaluateGeometryFolds(prepared, y, evar, fvar, groups);
            ASSERT_EQ(folds.size(), groups.size());
            // Zero extra chart evaluations during block cross-validation.
            EXPECT_EQ(counting_chart->coordinateCalls(),
                      static_cast<std::size_t>(n));
            EXPECT_EQ(counting_chart->jacobianCalls(),
                      static_cast<std::size_t>(n));

            Eigen::MatrixXd k_y = kernel.jointEnergyForceCovariance(prepared);
            k_y.diagonal().head(n).array() += evar;
            k_y.diagonal().tail(m - n).array() += fvar;

            for (std::size_t t = 0; t < groups.size(); ++t) {
                std::vector<Eigen::Index> b;
                b.reserve(groups[t].size() *
                          static_cast<std::size_t>(channels));
                for (const Eigen::Index geom: groups[t]) {
                    for (Eigen::Index c = 0; c < channels; ++c) {
                        b.push_back(c * n + geom);
                    }
                }
                std::vector<Eigen::Index> a;
                a.reserve(static_cast<std::size_t>(m) - b.size());
                for (Eigen::Index idx = 0; idx < m; ++idx) {
                    if (std::find(b.begin(), b.end(), idx) == b.end()) {
                        a.push_back(idx);
                    }
                }
                std::vector<Eigen::Index> ab = a;
                ab.insert(ab.end(), b.begin(), b.end());

                const auto na = static_cast<Eigen::Index>(a.size());
                const auto nb = static_cast<Eigen::Index>(b.size());
                MatLD k_perm(m, m);
                for (Eigen::Index r = 0; r < m; ++r) {
                    for (Eigen::Index c = 0; c < m; ++c) {
                        k_perm(r, c) = static_cast<long double>(
                            k_y(ab[static_cast<std::size_t>(r)],
                                ab[static_cast<std::size_t>(c)]));
                    }
                }
                const Eigen::LLT<MatLD> ref(k_perm);
                ASSERT_EQ(ref.info(), Eigen::Success);

                VecLD y_a(na);
                for (Eigen::Index r = 0; r < na; ++r) {
                    y_a(r) = static_cast<long double>(
                        y(a[static_cast<std::size_t>(r)]));
                }
                VecLD y_b(nb);
                for (Eigen::Index r = 0; r < nb; ++r) {
                    y_b(r) = static_cast<long double>(
                        y(b[static_cast<std::size_t>(r)]));
                }

                const auto la = ref.matrixLLT()
                                    .topLeftCorner(na, na)
                                    .triangularView<Eigen::Lower>();
                const VecLD z_a = la.solve(y_a);
                const VecLD res_ld =
                    y_b - ref.matrixLLT().bottomLeftCorner(nb, na) * z_a;
                const MatLD lc = ref.matrixLLT()
                                     .bottomRightCorner(nb, nb)
                                     .triangularView<Eigen::Lower>();
                const VecLD z_ld =
                    lc.triangularView<Eigen::Lower>().solve(res_ld);

                const Eigen::VectorXd ref_res = res_ld.cast<double>();
                const Eigen::VectorXd ref_var =
                    lc.rowwise().squaredNorm().cast<double>();
                const double ref_z2 = static_cast<double>(z_ld.squaredNorm());
                const double ref_lp =
                    -0.5 * (ref_z2 + static_cast<double>(nb) * log_two_pi) -
                    static_cast<double>(lc.diagonal().array().log().sum());

                const auto& got = folds[t];
                ASSERT_EQ(got.residual.size(), nb);
                ASSERT_EQ(got.observation_variance.size(), nb);
                EXPECT_LT((got.residual - ref_res).lpNorm<Eigen::Infinity>(),
                          1.0e-10);
                EXPECT_LT((got.observation_variance - ref_var)
                              .lpNorm<Eigen::Infinity>(),
                          1.0e-10);
                EXPECT_NEAR(got.mahalanobis_squared, ref_z2, 1.0e-9);
                EXPECT_NEAR(got.log_predictive_density, ref_lp, 1.0e-9);
            }
        }

        // Fold-order invariance and all-geometries-held-out prior behavior.
        std::vector<Eigen::Index> all_geoms(static_cast<std::size_t>(n));
        for (Eigen::Index i = 0; i < n; ++i) {
            all_geoms[static_cast<std::size_t>(i)] = i;
        }
        const auto special = kernel.evaluateGeometryFolds(
            prepared, y, 1.0e-4, 2.0e-4, {{4, 3, 2}, {2, 3, 4}, all_geoms});
        ASSERT_EQ(special.size(), 3U);
        EXPECT_NEAR(special[0].mahalanobis_squared,
                    special[1].mahalanobis_squared, 1.0e-10);
        EXPECT_NEAR(special[0].log_predictive_density,
                    special[1].log_predictive_density, 1.0e-10);
        for (Eigen::Index slot = 0; slot < 3; ++slot) {
            const Eigen::Index rev_slot = 2 - slot;
            EXPECT_LT(
                (special[0].residual.segment(slot * channels, channels) -
                 special[1].residual.segment(rev_slot * channels, channels))
                    .lpNorm<Eigen::Infinity>(),
                1.0e-11);
            EXPECT_LT((special[0].observation_variance.segment(slot * channels,
                                                               channels) -
                       special[1].observation_variance.segment(
                           rev_slot * channels, channels))
                          .lpNorm<Eigen::Infinity>(),
                      1.0e-11);
        }
        for (Eigen::Index i = 0; i < n; ++i) {
            for (Eigen::Index c = 0; c < channels; ++c) {
                EXPECT_NEAR(special[2].residual(i * channels + c), y(c * n + i),
                            1.0e-10);
            }
        }

        // Empty fold list returns empty vector.
        const auto empty_res =
            kernel.evaluateGeometryFolds(prepared, y, 1.0e-4, 2.0e-4, {});
        EXPECT_TRUE(empty_res.empty());
    }

    // Input validation, empty cache, and singular covariance rejection.
    Kernel::Config sing_cfg;
    sing_cfg.residual_variance = 0.0;
    const Kernel sing_kernel(base_chart, sing_cfg);
    const auto prepared_sing = sing_kernel.prepareJoint(pos);

    for (const auto& bad_fold:
         std::vector<std::vector<Eigen::Index>>{{}, {-1}, {n}, {2, 2}}) {
        EXPECT_THROW((void)sing_kernel.evaluateGeometryFolds(
                         prepared_sing, y, 1.0e-3, 1.0e-3, {bad_fold}),
                     std::invalid_argument);
    }
    EXPECT_THROW(
        (void)sing_kernel.evaluateGeometryFolds(
            prepared_sing, Eigen::VectorXd::Zero(3), 1.0e-3, 1.0e-3, {{0}}),
        std::invalid_argument);
    EXPECT_THROW((void)sing_kernel.evaluateGeometryFolds(
                     prepared_sing, y, -1.0e-3, 1.0e-3, {{0}}),
                 std::invalid_argument);
    EXPECT_THROW((void)sing_kernel.evaluateGeometryFolds(
                     prepared_sing, y, 1.0e-3, -1.0e-3, {{0}}),
                 std::invalid_argument);
    EXPECT_THROW((void)sing_kernel.evaluateGeometryFolds(prepared_sing, y, 0.0,
                                                         0.0, {{0}}),
                 std::runtime_error);

    const auto prepared_zero = sing_kernel.prepareJoint(Eigen::MatrixXd(0, 3));
    const auto zero_res = sing_kernel.evaluateGeometryFolds(
        prepared_zero, Eigen::VectorXd(0), 1.0e-3, 1.0e-3, {});
    EXPECT_TRUE(zero_res.empty());
    EXPECT_THROW((void)sing_kernel.evaluateGeometryFolds(
                     prepared_zero, Eigen::VectorXd(0), 1.0e-3, 1.0e-3, {{0}}),
                 std::invalid_argument);
}

TEST(SpectralMaternPullbackKernelTest,
     EvaluateGeometryFoldsIsBasisRotationInvariantUnlikeScalarLoo)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;

    struct LinearChart final : gpr::geometry::CoordinateChart {
        Eigen::VectorXd x0 = Eigen::VectorXd::Zero(2);
        Eigen::MatrixXd id = Eigen::MatrixXd::Identity(2, 2);
        Eigen::MatrixXd jac;
        explicit LinearChart(const Eigen::Matrix2d& q)
            : jac((Eigen::RowVector2d() << 1.0, 1.0).finished() * q.transpose())
        {
        }
        Eigen::Index rank() const noexcept override
        {
            return 1;
        }
        const Eigen::VectorXd& anchor() const noexcept override
        {
            return x0;
        }
        const Eigen::MatrixXd& tangentBasis() const noexcept override
        {
            return id;
        }
        const Eigen::MatrixXd& tangentProjector() const noexcept override
        {
            return id;
        }
        Eigen::VectorXd coordinates(const Eigen::VectorXd& x) const override
        {
            return jac * x;
        }
        Eigen::MatrixXd jacobian(const Eigen::VectorXd&) const override
        {
            return jac;
        }
    };

    const double c = std::sqrt(0.5);
    Eigen::Matrix2d rot;
    rot << c, c, -c, c;

    double joint_maha[2] = {0.0, 0.0};
    double joint_lpd[2] = {0.0, 0.0};
    double scalar_z2[2] = {0.0, 0.0};
    for (int arm = 0; arm < 2; ++arm) {
        const Eigen::Matrix2d q =
            arm ? rot : Eigen::Matrix2d::Identity().eval();
        Eigen::MatrixXd x(2, 2);
        Eigen::MatrixXd f(2, 2);
        x << 0.0, 0.0, 4.0, 0.0;
        f << 1.0, 1.0, 0.0, 0.0;
        x = (x * q.transpose()).eval();
        f = (f * q.transpose()).eval();

        Eigen::VectorXd y(6);
        y << 0.0, 0.0, f(0, 0), f(1, 0), f(0, 1), f(1, 1);

        Kernel::Config cfg;
        cfg.chart_scale = 1.0;
        const Kernel kernel(std::make_shared<LinearChart>(q), cfg);
        const auto prepared = kernel.prepareJoint(x);
        const auto diag =
            kernel.evaluateLooPredictions(prepared, y, 1e-4, 1e-4);
        const auto folds =
            kernel.evaluateGeometryFolds(prepared, y, 1e-4, 1e-4, {{0}, {1}});
        ASSERT_TRUE(diag.valid);
        ASSERT_EQ(folds.size(), 2U);
        scalar_z2[arm] =
            std::pow(y(2) - diag.loo_mean(2), 2) / diag.loo_variance(2);
        joint_maha[arm] = folds[0].mahalanobis_squared;
        joint_lpd[arm] = folds[0].log_predictive_density;
        EXPECT_LT((folds[0].residual.tail(2) - f.row(0).transpose()).norm(),
                  1.0e-11);
    }

    EXPECT_NEAR(joint_maha[0], joint_maha[1], 1.0e-11);
    EXPECT_NEAR(joint_lpd[0], joint_lpd[1], 1.0e-11);
    EXPECT_GT(scalar_z2[1], 100.0 * scalar_z2[0]);
}

TEST(SpectralMaternPullbackKernelTest,
     OptimizeHyperparametersReducesNlmlAndConvergesWithZeroChartEvals)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;
    const auto base_chart = std::make_shared<NonlinearRankDeficientChart>();
    const auto counting_chart = std::make_shared<CountingChart>(base_chart);
    const Eigen::MatrixXd pos = samplePositions3D12();
    const Eigen::Index n = pos.rows();
    const Eigen::VectorXd y = evaluateNonlinearConservativePes(pos, 1.0);
    const double energy_noise_var = 1.0e-3;
    const double force_noise_var = 2.0e-3;

    for (const auto smooth:
         {Kernel::Smoothness::Matern52, Kernel::Smoothness::Matern72}) {
        // Deliberately poor starting hyperparameters so optimization must
        // perform substantive descent in all 4 log-hyperparameters.
        Kernel::Config init_cfg;
        init_cfg.magnitude_variance = 12.0;
        init_cfg.length_scale = 0.22;
        init_cfg.smoothness = smooth;
        init_cfg.residual_variance = 2.5;
        init_cfg.residual_length_scale = 0.25;

        const Kernel kernel(counting_chart, init_cfg);
        counting_chart->resetCounts();
        const auto prepared = kernel.prepareJoint(pos);
        ASSERT_EQ(counting_chart->coordinateCalls(),
                  static_cast<std::size_t>(n));
        ASSERT_EQ(counting_chart->jacobianCalls(), static_cast<std::size_t>(n));

        const auto loo_before = kernel.evaluateLooPredictions(
            prepared, y, energy_noise_var, force_noise_var);
        ASSERT_TRUE(loo_before.valid);

        Kernel::HyperparameterOptimizationConfig opt_cfg;
        opt_cfg.max_iterations = 80;
        opt_cfg.lbfgs_memory = 8;
        opt_cfg.optimize_residual = true;
        opt_cfg.auto_initialize_from_data = false;

        const auto opt = kernel.optimizeHyperparameters(
            prepared, y, energy_noise_var, force_noise_var, opt_cfg);

        // Zero extra chart evaluations across the entire optimization loop.
        EXPECT_EQ(counting_chart->coordinateCalls(),
                  static_cast<std::size_t>(n));
        EXPECT_EQ(counting_chart->jacobianCalls(), static_cast<std::size_t>(n));

        EXPECT_TRUE(opt.converged);
        EXPECT_GT(opt.iterations, 0);
        EXPECT_GT(opt.function_evaluations, 0);
        EXPECT_TRUE(std::isfinite(opt.initial_nlml));
        EXPECT_TRUE(std::isfinite(opt.final_nlml));
        EXPECT_LT(opt.final_nlml, opt.initial_nlml - 1.0);
        EXPECT_LT(opt.grad_inf_norm, 1.0e-5);

        const Kernel opt_kernel =
            kernel.withHyperparameters(opt.best_hyperparameters);
        const auto loo_after = opt_kernel.evaluateLooPredictions(
            prepared, y, energy_noise_var, force_noise_var);
        ASSERT_TRUE(loo_after.valid);
        EXPECT_NEAR(loo_after.nlml, opt.final_nlml, 1.0e-12);
        EXPECT_LT(loo_after.energy_mae, loo_before.energy_mae);
        EXPECT_LT(loo_after.force_mae, loo_before.force_mae);
        EXPECT_GT(loo_after.loo_log_predictive_density,
                  loo_before.loo_log_predictive_density);

        // 2D mode (!optimize_residual) keeps fixed OAS residual and converges
        // with zero extra chart evaluations.
        Kernel::HyperparameterOptimizationConfig opt_2d_cfg;
        opt_2d_cfg.max_iterations = 80;
        opt_2d_cfg.optimize_residual = false;
        opt_2d_cfg.auto_initialize_from_data = true;

        const auto opt_2d = kernel.optimizeHyperparameters(
            prepared, y, energy_noise_var, force_noise_var, opt_2d_cfg);
        EXPECT_TRUE(opt_2d.converged);
        EXPECT_LE(opt_2d.final_nlml, opt_2d.initial_nlml);
        EXPECT_LT(opt_2d.grad_inf_norm, 1.0e-5);
        EXPECT_GT(opt_2d.best_hyperparameters.residual_variance, 0.0);

        // Confirm zero chart calls even after withHyperparameters, LOO, and
        // 2D opt.
        EXPECT_EQ(counting_chart->coordinateCalls(),
                  static_cast<std::size_t>(n));
        EXPECT_EQ(counting_chart->jacobianCalls(), static_cast<std::size_t>(n));
    }
}

TEST(SpectralMaternPullbackKernelTest,
     AutoInitializedOptimizationBeatsFixedDefaultsOnNoisyNonlinearPes)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const Eigen::MatrixXd pos = 1.4 * samplePositions3D12();
    const double energy_noise_var = 1.0e-2;
    const double force_noise_var = 2.25e-2;
    const Eigen::VectorXd y_noisy = evaluateNonlinearConservativePes(
        pos, 15.0, std::sqrt(energy_noise_var), std::sqrt(force_noise_var));

    // Uncalibrated default Config{}: sf2 = 1.0, ell = 1.0, residual_var = 0.0.
    const Kernel default_kernel(chart, Kernel::Config{});
    const auto prepared = default_kernel.prepareJoint(pos);

    const double default_oas = Kernel::oasResidualVariance(
        prepared, default_kernel.magnitudeVariance(),
        default_kernel.lengthScale(), default_kernel.residualLengthScale(),
        default_kernel.smoothness());
    const Kernel fixed_default_kernel = default_kernel.withHyperparameters(
        default_kernel.magnitudeVariance(), default_kernel.lengthScale(),
        default_oas, default_kernel.residualLengthScale());
    const auto loo_default = fixed_default_kernel.evaluateLooPredictions(
        prepared, y_noisy, energy_noise_var, force_noise_var);
    ASSERT_TRUE(loo_default.valid);

    // Parameter-free auto-initialized optimization (no manual initial guesses).
    const auto opt = default_kernel.optimizeHyperparameters(
        prepared, y_noisy, energy_noise_var, force_noise_var);
    EXPECT_TRUE(opt.converged);
    EXPECT_LT(opt.grad_inf_norm, 1.0e-5);
    EXPECT_LT(opt.final_nlml, opt.initial_nlml);
    EXPECT_LT(opt.final_nlml, loo_default.nlml - 10.0);
    EXPECT_GT(opt.best_hyperparameters.magnitude_variance, 1.0);
    EXPECT_GT(opt.best_hyperparameters.length_scale, 0.0);
    EXPECT_GT(opt.best_hyperparameters.residual_variance, 0.0);
    EXPECT_GT(opt.best_hyperparameters.residual_length_scale, 0.0);

    const Kernel opt_kernel =
        default_kernel.withHyperparameters(opt.best_hyperparameters);
    const auto loo_opt = opt_kernel.evaluateLooPredictions(
        prepared, y_noisy, energy_noise_var, force_noise_var);
    ASSERT_TRUE(loo_opt.valid);
    EXPECT_LT(loo_opt.energy_mae, loo_default.energy_mae);
    EXPECT_LT(loo_opt.force_mae, loo_default.force_mae);
    EXPECT_GT(loo_opt.loo_log_predictive_density,
              loo_default.loo_log_predictive_density);

    // Degenerate-energy fallback: constant energy offset with nonzero forces
    // must initialize sf2 from trace-matched force variance and converge.
    Eigen::VectorXd y_const_e = y_noisy;
    y_const_e.head(pos.rows()).setConstant(-42.5);
    const auto opt_degen = default_kernel.optimizeHyperparameters(
        prepared, y_const_e, energy_noise_var, force_noise_var);
    EXPECT_TRUE(std::isfinite(opt_degen.final_nlml));
    EXPECT_LE(opt_degen.final_nlml, opt_degen.initial_nlml);
    EXPECT_GT(opt_degen.best_hyperparameters.magnitude_variance, 0.0);
}

TEST(SpectralMaternPullbackKernelTest,
     AnalyticMeanHessianVectorMatchesFiniteDifferenceMatern52And72)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;
    using MeanCurvature = gpr::KernelOperator::MeanCurvature;

    const Eigen::MatrixXd train = samplePositions3D();
    const Eigen::Index n = train.rows();
    const Eigen::Index dim = train.cols();

    // Non-trivial Observation [E; G] posterior weights.
    Eigen::VectorXd alpha(n * (dim + 1));
    for (Eigen::Index i = 0; i < alpha.size(); ++i) {
        alpha(i) = std::sin(0.63 * static_cast<double>(i + 1)) +
                   0.35 * std::cos(0.41 * static_cast<double>(i));
    }

    Eigen::VectorXd x_query(dim);
    x_query << 0.28, -0.17, 0.52;
    Eigen::VectorXd dir(dim);
    dir << 0.55, -0.70, 0.45;

    struct ChartCase {
        std::shared_ptr<const gpr::geometry::CoordinateChart> chart;
        MeanCurvature expected_curvature;
    };
    const std::vector<ChartCase> charts = {
        {identityChart3D(), MeanCurvature::Exact},
        {std::make_shared<AnalyticNonlinearChart>(), MeanCurvature::Exact},
        {std::make_shared<NonlinearRankDeficientChart>(),
         MeanCurvature::Unknown},
    };

    for (const auto& entry: charts) {
        for (const auto smooth:
             {Kernel::Smoothness::Matern52, Kernel::Smoothness::Matern72}) {
            for (const double residual_var: {0.0, 0.18}) {
                Kernel::Config cfg;
                cfg.magnitude_variance = 1.65;
                cfg.length_scale = 0.82;
                cfg.smoothness = smooth;
                cfg.residual_variance = residual_var;
                cfg.residual_length_scale = 1.15;

                const Kernel kernel(entry.chart, cfg);
                EXPECT_EQ(kernel.meanCurvature(), entry.expected_curvature);

                // Verify posteriorMeanGradient matches prepareMean,
                // applyJointCrossCovariance, and explicit cross-covariance.
                const Eigen::VectorXd grad =
                    kernel.posteriorMeanGradient(x_query, train, alpha);
                const Eigen::VectorXd pred_mean =
                    kernel.prepareMean(train, alpha)(x_query.transpose());
                const Eigen::VectorXd pred_apply =
                    kernel.applyJointCrossCovariance(x_query.transpose(), train,
                                                     alpha);
                const Eigen::VectorXd pred_ref =
                    kernel.jointEnergyGradientCrossCovariance(
                        x_query.transpose(), train) *
                    alpha;
                EXPECT_LT((pred_mean - pred_ref).norm(),
                          1.0e-12 * std::max(1.0, pred_ref.norm()));
                EXPECT_LT((pred_apply - pred_mean).norm(),
                          1.0e-13 * std::max(1.0, pred_mean.norm()));
                EXPECT_LT((grad - pred_mean.tail(dim)).norm(),
                          1.0e-12 * std::max(1.0, grad.norm()));

                // Verify consistency across meanHessianVector,
                // prepareMeanHessianVector, and prepareMeanHessian.
                Eigen::VectorXd hvp_direct;
                Eigen::VectorXd hvp_vec;
                Eigen::VectorXd hvp_hess;
                ASSERT_TRUE(kernel.meanHessianVector(train, alpha, x_query, dir,
                                                     hvp_direct));
                const auto prep_vec =
                    kernel.prepareMeanHessianVector(train, alpha);
                ASSERT_TRUE(static_cast<bool>(prep_vec));
                ASSERT_TRUE(prep_vec(x_query, dir, hvp_vec));

                const auto prep_hess = kernel.prepareMeanHessian(train, alpha);
                ASSERT_TRUE(static_cast<bool>(prep_hess));
                const auto at_pos = prep_hess(x_query);
                ASSERT_TRUE(static_cast<bool>(at_pos));
                ASSERT_TRUE(at_pos(dir, hvp_hess));

                const double hvp_scale = std::max(1.0, hvp_direct.norm());
                EXPECT_LT((hvp_direct - hvp_vec).norm(), 1.0e-13 * hvp_scale);
                EXPECT_LT((hvp_direct - hvp_hess).norm(), 1.0e-13 * hvp_scale);

                // Central finite difference of exact posterior gradient.
                const double h = adaptiveCentralFdStep(x_query, dir);
                const Eigen::VectorXd fd =
                    (kernel.posteriorMeanGradient(x_query + h * dir, train,
                                                  alpha) -
                     kernel.posteriorMeanGradient(x_query - h * dir, train,
                                                  alpha)) /
                    (2.0 * h);
                EXPECT_LT((hvp_direct - fd).norm(),
                          1.0e-7 * std::max(1.0, fd.norm()));

                // Zero tangent yields exact zero action.
                Eigen::VectorXd zero_hvp;
                ASSERT_TRUE(at_pos(Eigen::VectorXd::Zero(dim), zero_hvp));
                EXPECT_TRUE(zero_hvp.isZero(0.0));

                // Derivative modes refuse mean curvature cleanly.
                Kernel deriv_kernel = kernel;
                deriv_kernel.setDerivative(Kernel::Derivative::LogLengthScale);
                EXPECT_EQ(deriv_kernel.meanCurvature(), MeanCurvature::Refused);
                EXPECT_FALSE(static_cast<bool>(
                    deriv_kernel.prepareMeanHessian(train, alpha)));
                EXPECT_FALSE(deriv_kernel.meanHessianVector(
                    train, alpha, x_query, dir, hvp_vec));
            }
        }
    }

    // Cross-check unscaled pure Matern52 HVP against gpr::Matern52 reference.
    const auto analytic_chart = std::make_shared<AnalyticNonlinearChart>();
    Kernel::Config m52_cfg;
    m52_cfg.magnitude_variance = 1.9;
    m52_cfg.length_scale = 0.85;
    m52_cfg.smoothness = Kernel::Smoothness::Matern52;
    m52_cfg.chart_scale = 1.0;
    m52_cfg.residual_variance = 0.0;
    const Kernel spec_m52(analytic_chart, m52_cfg);
    const gpr::Matern52 ref_m52(analytic_chart, m52_cfg.magnitude_variance,
                                m52_cfg.length_scale);
    Eigen::VectorXd hvp_spec;
    Eigen::VectorXd hvp_ref;
    ASSERT_TRUE(
        spec_m52.meanHessianVector(train, alpha, x_query, dir, hvp_spec));
    ASSERT_TRUE(ref_m52.meanHessianVector(train, alpha, x_query, dir, hvp_ref));
    EXPECT_LT((hvp_spec - hvp_ref).norm(),
              1.0e-12 * std::max(1.0, hvp_ref.norm()));
}

TEST(SpectralMaternPullbackKernelTest,
     Matern72MeanHessianIsSmoothAtTrainingPoint)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;

    const Eigen::MatrixXd train = samplePositions3D();
    const Eigen::Index n = train.rows();
    const Eigen::Index dim = train.cols();

    Eigen::VectorXd alpha(n * (dim + 1));
    for (Eigen::Index i = 0; i < alpha.size(); ++i) {
        alpha(i) = std::cos(0.57 * static_cast<double>(i + 1)) -
                   0.4 * std::sin(0.31 * static_cast<double>(i));
    }

    // Exact training point x = x_0 where q = 0 (delta_0 = 0).
    const Eigen::VectorXd x0 = train.row(0).transpose();
    Eigen::VectorXd u(dim);
    u << 0.42, -0.63, 0.58;
    Eigen::VectorXd v(dim);
    v << -0.51, 0.29, 0.74;

    const std::vector<std::shared_ptr<const gpr::geometry::CoordinateChart>>
        charts = {
            identityChart3D(),
            std::make_shared<AnalyticNonlinearChart>(),
        };

    for (const auto& chart: charts) {
        // Pure Matern-7/2 is globally C^3 even at q = 0.
        Kernel::Config cfg;
        cfg.magnitude_variance = 1.75;
        cfg.length_scale = 0.85;
        cfg.smoothness = Kernel::Smoothness::Matern72;
        cfg.residual_variance = 0.0;

        const Kernel kernel(chart, cfg);
        Eigen::VectorXd hu;
        Eigen::VectorXd hv;
        ASSERT_TRUE(kernel.meanHessianVector(train, alpha, x0, u, hu));
        ASSERT_TRUE(kernel.meanHessianVector(train, alpha, x0, v, hv));
        EXPECT_TRUE(hu.allFinite());
        EXPECT_TRUE(hv.allFinite());

        const double hu_step = adaptiveCentralFdStep(x0, u);
        const Eigen::VectorXd fd_u =
            (kernel.posteriorMeanGradient(x0 + hu_step * u, train, alpha) -
             kernel.posteriorMeanGradient(x0 - hu_step * u, train, alpha)) /
            (2.0 * hu_step);
        EXPECT_LT((hu - fd_u).norm(), 1.0e-7 * std::max(1.0, fd_u.norm()));

        const double hv_step = adaptiveCentralFdStep(x0, v);
        const Eigen::VectorXd fd_v =
            (kernel.posteriorMeanGradient(x0 + hv_step * v, train, alpha) -
             kernel.posteriorMeanGradient(x0 - hv_step * v, train, alpha)) /
            (2.0 * hv_step);
        EXPECT_LT((hv - fd_v).norm(), 1.0e-7 * std::max(1.0, fd_v.norm()));

        const double sym_scale =
            std::max(1.0, std::abs(u.dot(hv)) + std::abs(v.dot(hu)));
        EXPECT_LT(std::abs(u.dot(hv) - v.dot(hu)), 1.0e-13 * sym_scale);

        // Continuity across q = 0 (no 1/r singularity).
        const double tiny = std::sqrt(std::numeric_limits<double>::epsilon());
        Eigen::VectorXd hu_near;
        ASSERT_TRUE(
            kernel.meanHessianVector(train, alpha, x0 + tiny * v, u, hu_near));
        EXPECT_TRUE(hu_near.allFinite());
        EXPECT_LT((hu_near - hu).norm(), 1.0e-6 * std::max(1.0, hu.norm()));

        // Verify Matern-7/2 with isotropic Matern-5/2 residual and pure
        // Matern-5/2 stay finite and symmetric at q = 0 (cusp guard active).
        for (const auto smooth:
             {Kernel::Smoothness::Matern52, Kernel::Smoothness::Matern72}) {
            Kernel::Config guarded_cfg = cfg;
            guarded_cfg.smoothness = smooth;
            guarded_cfg.residual_variance = 0.15;
            guarded_cfg.residual_length_scale = 1.1;
            const Kernel guarded_kernel(chart, guarded_cfg);
            Eigen::VectorXd gu;
            Eigen::VectorXd gv;
            ASSERT_TRUE(
                guarded_kernel.meanHessianVector(train, alpha, x0, u, gu));
            ASSERT_TRUE(
                guarded_kernel.meanHessianVector(train, alpha, x0, v, gv));
            EXPECT_TRUE(gu.allFinite());
            EXPECT_TRUE(gv.allFinite());
            const double g_scale =
                std::max(1.0, std::abs(u.dot(gv)) + std::abs(v.dot(gu)));
            EXPECT_LT(std::abs(u.dot(gv) - v.dot(gu)), 1.0e-13 * g_scale);
        }
    }
}

TEST(SpectralMaternPullbackKernelTest, MeanHessianIsSymmetric)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;

    const Eigen::MatrixXd train = samplePositions3D();
    const Eigen::Index n = train.rows();
    const Eigen::Index dim = train.cols();

    Eigen::VectorXd alpha(n * (dim + 1));
    for (Eigen::Index i = 0; i < alpha.size(); ++i) {
        alpha(i) = std::sin(0.71 * static_cast<double>(i + 1)) -
                   0.28 * std::cos(0.37 * static_cast<double>(i));
    }

    Eigen::VectorXd x_query(dim);
    x_query << -0.12, 0.37, 0.44;
    Eigen::VectorXd u(dim);
    u << 0.65, -0.40, 0.72;
    Eigen::VectorXd v(dim);
    v << -0.33, 0.88, -0.25;

    struct SymCase {
        std::shared_ptr<const gpr::geometry::CoordinateChart> chart;
        double tol;
    };
    const std::vector<SymCase> cases = {
        {identityChart3D(), 1.0e-13},
        {std::make_shared<AnalyticNonlinearChart>(), 1.0e-13},
        {std::make_shared<NonlinearRankDeficientChart>(), 1.0e-9},
    };

    for (const auto& entry: cases) {
        for (const auto smooth:
             {Kernel::Smoothness::Matern52, Kernel::Smoothness::Matern72}) {
            for (const double residual_var: {0.0, 0.21}) {
                Kernel::Config cfg;
                cfg.magnitude_variance = 1.8;
                cfg.length_scale = 0.78;
                cfg.smoothness = smooth;
                cfg.residual_variance = residual_var;
                cfg.residual_length_scale = 1.05;

                const Kernel kernel(entry.chart, cfg);
                const auto prep = kernel.prepareMeanHessian(train, alpha);
                ASSERT_TRUE(static_cast<bool>(prep));
                const auto at_pos = prep(x_query);
                ASSERT_TRUE(static_cast<bool>(at_pos));

                Eigen::VectorXd hu;
                Eigen::VectorXd hv;
                ASSERT_TRUE(at_pos(u, hu));
                ASSERT_TRUE(at_pos(v, hv));

                const double pair_scale =
                    std::max(1.0, std::abs(u.dot(hv)) + std::abs(v.dot(hu)));
                EXPECT_LT(std::abs(u.dot(hv) - v.dot(hu)),
                          entry.tol * pair_scale);

                // Assemble full Hessian matrix via coordinate basis actions.
                Eigen::MatrixXd hess(dim, dim);
                Eigen::VectorXd col;
                for (Eigen::Index d = 0; d < dim; ++d) {
                    ASSERT_TRUE(at_pos(Eigen::VectorXd::Unit(dim, d), col));
                    hess.col(d) = col;
                }
                const double mat_scale =
                    std::max(1.0, hess.cwiseAbs().maxCoeff());
                EXPECT_LT((hess - hess.transpose()).cwiseAbs().maxCoeff(),
                          entry.tol * mat_scale);
            }
        }
    }
}

#ifdef GPR_HAS_RGDESC
namespace {

template <typename PlanT>
concept RgdescPlanHasSecondOrder =
    requires(const PlanT& p) { p.supports_second_order(); };

}  // namespace

TEST(SpectralMaternPullbackKernelTest,
     RgdescPullbackChartEndToEndOptimizationAndLoo)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;

    // 3-atom H2O anchor configuration (9 Cartesian DOFs).
    Eigen::VectorXd anchor(9);
    anchor << 0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0;

    // 8 distinct internal water geometries with small rigid 3D tilts.
    const double geom_specs[8][4] = {
        {0.96, 0.96, 104.5, 0.00},  {1.04, 0.94, 108.0, 0.12},
        {0.89, 1.03, 101.0, -0.15}, {1.08, 1.06, 98.0, 0.22},
        {0.92, 0.91, 112.0, -0.20}, {1.01, 0.98, 95.0, 0.18},
        {0.95, 1.09, 106.5, -0.10}, {1.12, 0.92, 115.0, 0.25},
    };
    const Eigen::Index n = 8;
    const Eigen::Index dim = 9;
    Eigen::MatrixXd positions(n, dim);
    Eigen::VectorXd targets((1 + dim) * n);

    for (Eigen::Index i = 0; i < n; ++i) {
        const double r1 = geom_specs[i][0];
        const double r2 = geom_specs[i][1];
        const double theta =
            geom_specs[i][2] * std::numbers::pi_v<double> / 180.0;
        const double tilt = geom_specs[i][3];

        Eigen::Vector3d p0(0.0, 0.0, 0.0);
        Eigen::Vector3d p1(r1, 0.0, 0.0);
        Eigen::Vector3d p2(r2 * std::cos(theta),
                           r2 * std::sin(theta) * std::cos(tilt),
                           r2 * std::sin(theta) * std::sin(tilt));

        Eigen::VectorXd x(9);
        x << p0, p1, p2;
        positions.row(i) = x.transpose();

        // Smooth SE(3)-invariant Morse O-H + harmonic H-H PES with exact
        // analytical forces F = -grad E.
        double energy = 0.0;
        Eigen::VectorXd grad = Eigen::VectorXd::Zero(9);
        auto add_morse = [&](int a, int b, const Eigen::Vector3d& ra,
                             const Eigen::Vector3d& rb, double de, double alpha,
                             double re) {
            const Eigen::Vector3d d = rb - ra;
            const double r = d.norm();
            const double ex = std::exp(-alpha * (r - re));
            const double term = 1.0 - ex;
            energy += de * term * term;
            const double de_dr = 2.0 * de * term * alpha * ex;
            const Eigen::Vector3d g = (de_dr / r) * d;
            grad.segment<3>(3 * b) += g;
            grad.segment<3>(3 * a) -= g;
        };
        add_morse(0, 1, p0, p1, 4.5, 1.8, 0.96);
        add_morse(0, 2, p0, p2, 4.5, 1.8, 0.96);

        const Eigen::Vector3d d12 = p2 - p1;
        const double r12 = d12.norm();
        energy += 0.5 * 2.0 * (r12 - 1.52) * (r12 - 1.52);
        const Eigen::Vector3d g12 = (2.0 * (r12 - 1.52) / r12) * d12;
        grad.segment<3>(6) += g12;
        grad.segment<3>(3) -= g12;

        targets(i) = energy;
        for (Eigen::Index d = 0; d < dim; ++d) {
            targets((1 + d) * n + i) = -grad(d);
        }
    }

    auto verify_chart_fd = [](const gpr::geometry::CoordinateChart& chart,
                              const Eigen::VectorXd& x, double tol) {
        const Eigen::MatrixXd jac = chart.jacobian(x);
        ASSERT_EQ(jac.rows(), chart.rank());
        ASSERT_EQ(jac.cols(), x.size());
        const double h = 1.0e-6;
        for (Eigen::Index col = 0; col < x.size(); ++col) {
            Eigen::VectorXd xp = x;
            Eigen::VectorXd xm = x;
            xp(col) += h;
            xm(col) -= h;
            const Eigen::VectorXd fd =
                (chart.coordinates(xp) - chart.coordinates(xm)) / (2.0 * h);
            EXPECT_LT((jac.col(col) - fd).norm(),
                      tol * std::max(1.0, fd.norm()));
        }
    };

    const double energy_noise_var = 1.0e-3;
    const double force_noise_var = 1.0e-3;

    // 1. Morse pairwise coordinate pullback chart end-to-end.
    gpr::RgdescPullbackChart::SystemSpec morse_spec;
    morse_spec.anchor_positions = anchor;
    morse_spec.atomic_numbers = {8, 1, 1};
    const auto morse_chart = gpr::RgdescPullbackChart::morse(morse_spec);
    ASSERT_TRUE(morse_chart->valid());
    EXPECT_EQ(morse_chart->rank(), 3);
    EXPECT_EQ(morse_chart->anchor().size(), dim);
    EXPECT_EQ(morse_chart->effectiveAnchorRank(), 3);
    verify_chart_fd(*morse_chart, positions.row(1).transpose(), 1.0e-6);

    // Exact analytic second-order directional Jacobian matches central FD
    // when compiled against rgdesc with second-order support (v0.2.0+).
    if constexpr (RgdescPlanHasSecondOrder<rgdesc::Plan>) {
        ASSERT_TRUE(morse_chart->providesDirectionalJacobian());
        const Eigen::VectorXd x_eval = positions.row(1).transpose();
        Eigen::VectorXd dir(dim);
        dir << 0.11, -0.07, 0.05, -0.08, 0.13, -0.04, 0.06, -0.09, 0.12;
        const Eigen::MatrixXd dj =
            morse_chart->directionalJacobian(x_eval, dir);
        ASSERT_EQ(dj.rows(), morse_chart->rank());
        ASSERT_EQ(dj.cols(), dim);
        const double h_d = 1.0e-6;
        const Eigen::MatrixXd dj_fd =
            (morse_chart->jacobian(x_eval + h_d * dir) -
             morse_chart->jacobian(x_eval - h_d * dir)) /
            (2.0 * h_d);
        EXPECT_LT((dj - dj_fd).norm(), 1.0e-6 * std::max(1.0, dj_fd.norm()));
    } else {
        EXPECT_FALSE(morse_chart->providesDirectionalJacobian());
        EXPECT_EQ(morse_chart
                      ->directionalJacobian(positions.row(1).transpose(),
                                            Eigen::VectorXd::Ones(dim))
                      .size(),
                  0);
    }

    const auto counting_morse = std::make_shared<CountingChart>(morse_chart);
    const Kernel morse_kernel(counting_morse, Kernel::Config{});
    counting_morse->resetCounts();
    const auto morse_prepared = morse_kernel.prepareJoint(positions);
    ASSERT_EQ(counting_morse->coordinateCalls(), static_cast<std::size_t>(n));
    ASSERT_EQ(counting_morse->jacobianCalls(), static_cast<std::size_t>(n));

    Kernel::HyperparameterOptimizationConfig opt_cfg;
    opt_cfg.max_iterations = 150;
    const auto morse_opt = morse_kernel.optimizeHyperparameters(
        morse_prepared, targets, energy_noise_var, force_noise_var, opt_cfg);
    EXPECT_EQ(counting_morse->coordinateCalls(), static_cast<std::size_t>(n));
    EXPECT_EQ(counting_morse->jacobianCalls(), static_cast<std::size_t>(n));
    EXPECT_TRUE(morse_opt.converged);
    EXPECT_LT(morse_opt.final_nlml, morse_opt.initial_nlml);
    EXPECT_LT(morse_opt.grad_inf_norm, 1.0e-5);

    const auto morse_loo =
        morse_kernel.withHyperparameters(morse_opt.best_hyperparameters)
            .evaluateLooPredictions(morse_prepared, targets, energy_noise_var,
                                    force_noise_var);
    ASSERT_TRUE(morse_loo.valid);
    EXPECT_TRUE((morse_loo.loo_variance.array() > 0.0).all());
    EXPECT_TRUE(std::isfinite(morse_loo.energy_mae));
    EXPECT_TRUE(std::isfinite(morse_loo.force_mae));
    EXPECT_LT(morse_loo.energy_mae, 0.05);
    EXPECT_LT(morse_loo.force_mae, 0.1);
    EXPECT_TRUE(std::isfinite(morse_loo.loo_log_predictive_density));

    // 2. Species-resolved SOAP pullback chart end-to-end.
    gpr::RgdescPullbackChart::SystemSpec soap_spec;
    soap_spec.anchor_positions = anchor;
    soap_spec.atomic_numbers = {8, 1, 1};
    rgdesc_soap_config_t soap_cfg = rgdesc_soap_config_default();
    soap_cfg.cutoff = 4.0;
    soap_cfg.max_radial = 4u;
    soap_cfg.max_angular = 3u;
    soap_cfg.aggregation = RGDESC_AGG_PER_ATOM;
    soap_cfg.normalization = RGDESC_NORM_CONTRACTIVE_L2;
    const auto soap_chart = gpr::RgdescPullbackChart::soap(soap_spec, soap_cfg);
    ASSERT_TRUE(soap_chart->valid());
    EXPECT_GT(soap_chart->rank(), 0);
    EXPECT_EQ(soap_chart->anchor().size(), dim);
    EXPECT_EQ(soap_chart->effectiveAnchorRank(), 3);
    verify_chart_fd(*soap_chart, positions.row(1).transpose(), 1.0e-5);

    const auto counting_soap = std::make_shared<CountingChart>(soap_chart);
    const Kernel soap_kernel(counting_soap, Kernel::Config{});
    counting_soap->resetCounts();
    const auto soap_prepared = soap_kernel.prepareJoint(positions);
    ASSERT_EQ(counting_soap->coordinateCalls(), static_cast<std::size_t>(n));
    ASSERT_EQ(counting_soap->jacobianCalls(), static_cast<std::size_t>(n));

    const auto soap_opt = soap_kernel.optimizeHyperparameters(
        soap_prepared, targets, energy_noise_var, force_noise_var, opt_cfg);
    EXPECT_EQ(counting_soap->coordinateCalls(), static_cast<std::size_t>(n));
    EXPECT_EQ(counting_soap->jacobianCalls(), static_cast<std::size_t>(n));
    EXPECT_TRUE(soap_opt.converged);
    EXPECT_LT(soap_opt.final_nlml, soap_opt.initial_nlml);
    EXPECT_LT(soap_opt.grad_inf_norm, 1.0e-5);

    const auto soap_loo =
        soap_kernel.withHyperparameters(soap_opt.best_hyperparameters)
            .evaluateLooPredictions(soap_prepared, targets, energy_noise_var,
                                    force_noise_var);
    ASSERT_TRUE(soap_loo.valid);
    EXPECT_TRUE((soap_loo.loo_variance.array() > 0.0).all());
    EXPECT_TRUE(std::isfinite(soap_loo.energy_mae));
    EXPECT_TRUE(std::isfinite(soap_loo.force_mae));
    EXPECT_TRUE(std::isfinite(soap_loo.loo_log_predictive_density));

    // 3. Frozen-atom moving_mask support with InvDist chart.
    gpr::RgdescPullbackChart::SystemSpec frozen_spec;
    frozen_spec.anchor_positions = anchor;
    frozen_spec.atomic_numbers = {8, 1, 1};
    frozen_spec.moving_mask = {0u, 1u, 1u};
    const auto inv_chart = gpr::RgdescPullbackChart::invdist(frozen_spec);
    ASSERT_TRUE(inv_chart->valid());
    EXPECT_EQ(inv_chart->anchor().size(), 6);
    verify_chart_fd(*inv_chart, inv_chart->anchor(), 1.0e-6);
}

TEST(SpectralMaternPullbackKernelTest,
     RgdescPullbackChartSecondOrderMatchesFiniteDifference)
{
    Eigen::VectorXd anchor(9);
    anchor << 0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0;

    // Non-anchor, non-planar 3-atom H2O query configuration well inside cutoff.
    Eigen::VectorXd x_full(9);
    x_full << 0.05, -0.04, 0.03, 1.05, 0.08, -0.06, -0.29, 0.97, 0.11;

    gpr::RgdescPullbackChart::SystemSpec full_spec;
    full_spec.anchor_positions = anchor;
    full_spec.atomic_numbers = {8, 1, 1};

    const auto morse_chart = gpr::RgdescPullbackChart::morse(full_spec);

    rgdesc_soap_config_t soap_cfg = rgdesc_soap_config_default();
    soap_cfg.cutoff = 4.0;
    soap_cfg.max_radial = 4u;
    soap_cfg.max_angular = 3u;
    soap_cfg.aggregation = RGDESC_AGG_PER_ATOM;
    soap_cfg.normalization = RGDESC_NORM_CONTRACTIVE_L2;
    const auto soap_chart = gpr::RgdescPullbackChart::soap(full_spec, soap_cfg);

    // Frozen-atom spec (oxygen frozen, both hydrogens mobile: 6 active DOFs).
    gpr::RgdescPullbackChart::SystemSpec frozen_spec = full_spec;
    frozen_spec.moving_mask = {0u, 1u, 1u};
    const auto frozen_morse_chart =
        gpr::RgdescPullbackChart::morse(frozen_spec);
    Eigen::VectorXd x_frozen = x_full.tail(6);

    auto verify_chart = [](const gpr::RgdescPullbackChart& chart,
                           const Eigen::VectorXd& x) {
        const Eigen::Index dof = chart.anchor().size();
        const Eigen::Index rank = chart.rank();
        ASSERT_EQ(x.size(), dof);

        // Zero-overhead evaluateWithJacobian matches coordinates() &
        // jacobian().
        Eigen::VectorXd coords_fused;
        Eigen::MatrixXd jac_fused;
        chart.evaluateWithJacobian(x, coords_fused, jac_fused);
        const Eigen::VectorXd coords_ref = chart.coordinates(x);
        const Eigen::MatrixXd jac_ref = chart.jacobian(x);
        EXPECT_LT((coords_fused - coords_ref).norm(),
                  1.0e-14 * std::max(1.0, coords_ref.norm()));
        EXPECT_LT((jac_fused - jac_ref).norm(),
                  1.0e-14 * std::max(1.0, jac_ref.norm()));

        if constexpr (gpr::RgdescPullbackChart::kHasSecondOrderApi) {
            ASSERT_TRUE(chart.supportsSecondOrder());
            ASSERT_TRUE(chart.providesDirectionalJacobian());

            Eigen::VectorXd u(dof);
            Eigen::VectorXd v(dof);
            for (Eigen::Index i = 0; i < dof; ++i) {
                u(i) = std::sin(0.83 * static_cast<double>(i + 1)) - 0.15;
                v(i) = std::cos(0.67 * static_cast<double>(i + 1)) + 0.12;
            }
            Eigen::VectorXd w(rank);
            for (Eigen::Index mu = 0; mu < rank; ++mu) {
                w(mu) = std::sin(0.47 * static_cast<double>(mu + 1)) +
                        0.25 * std::cos(0.29 * static_cast<double>(mu));
            }

            // 1. Exact directionalSecondDerivative symmetry and FD match.
            const Eigen::VectorXd d2_uv =
                chart.directionalSecondDerivative(x, u, v);
            const Eigen::VectorXd d2_vu =
                chart.directionalSecondDerivative(x, v, u);
            ASSERT_EQ(d2_uv.size(), rank);
            EXPECT_LT((d2_uv - d2_vu).norm(),
                      1.0e-12 * std::max(1.0, d2_uv.norm()));

            const double h = adaptiveCentralFdStep(x, v);
            const Eigen::MatrixXd j_plus = chart.jacobian(x + h * v);
            const Eigen::MatrixXd j_minus = chart.jacobian(x - h * v);
            const Eigen::VectorXd fd_d2 =
                (j_plus * u - j_minus * u) / (2.0 * h);
            EXPECT_LT((d2_uv - fd_d2).norm(),
                      1.0e-7 * std::max(1.0, fd_d2.norm()));

            // 2. Exact O(1) matrix-free weightedHessianVector FD match.
            const Eigen::VectorXd whv = chart.weightedHessianVector(x, v, w);
            ASSERT_EQ(whv.size(), dof);
            const Eigen::VectorXd fd_whv =
                (j_plus.transpose() * w - j_minus.transpose() * w) / (2.0 * h);
            EXPECT_LT((whv - fd_whv).norm(),
                      1.0e-7 * std::max(1.0, fd_whv.norm()));

            // 3. Exact adjoint identity <w, D^2 p(x)[u, v]> = <u, (D_v J)^T w>.
            const double lhs_adj = w.dot(d2_uv);
            const double rhs_adj = u.dot(whv);
            EXPECT_LT(
                std::abs(lhs_adj - rhs_adj),
                1.0e-12 * std::max(1.0, std::abs(lhs_adj) + std::abs(rhs_adj)));

            // 4. Consistency with dense directionalJacobian(x, v)^T * w.
            const Eigen::VectorXd dj_whv =
                chart.directionalJacobian(x, v).transpose() * w;
            EXPECT_LT((whv - dj_whv).norm(),
                      1.0e-12 * std::max(1.0, whv.norm()));

            // 5. Zero-input fast paths.
            EXPECT_TRUE(chart
                            .directionalSecondDerivative(
                                x, Eigen::VectorXd::Zero(dof), v)
                            .isZero(0.0));
            EXPECT_TRUE(
                chart.weightedHessianVector(x, Eigen::VectorXd::Zero(dof), w)
                    .isZero(0.0));
            EXPECT_TRUE(
                chart.weightedHessianVector(x, v, Eigen::VectorXd::Zero(rank))
                    .isZero(0.0));

            // 6. Pullback metric inner product, Christoffel symmetry, and
            //    normal curvature diagnostics under OAS and explicit damping.
            for (const double damping: {0.0, 0.05}) {
                const double g_uv = chart.metricInner(x, u, v, damping);
                const double g_vu = chart.metricInner(x, v, u, damping);
                const double g_uu = chart.metricInner(x, u, u, damping);
                EXPECT_GT(g_uu, 0.0);
                EXPECT_LT(
                    std::abs(g_uv - g_vu),
                    1.0e-13 * std::max(1.0, std::abs(g_uv) + std::abs(g_vu)));

                const Eigen::VectorXd gam_uv =
                    chart.christoffel(x, u, v, damping);
                const Eigen::VectorXd gam_vu =
                    chart.christoffel(x, v, u, damping);
                EXPECT_TRUE(gam_uv.allFinite());
                EXPECT_LT((gam_uv - gam_vu).norm(),
                          1.0e-12 * std::max(1.0, gam_uv.norm()));

                const auto nc = chart.normalCurvature(x, v, damping);
                EXPECT_TRUE(std::isfinite(nc.kappa_normal) &&
                            nc.kappa_normal >= 0.0);
                EXPECT_TRUE(std::isfinite(nc.acceleration_ratio) &&
                            nc.acceleration_ratio >= 0.0);
            }

            // 7. Explicit translation-removal horizontal subspace contract.
            if (!chart.hasFrozenAtoms()) {
                EXPECT_TRUE(chart.supportsTranslationRemoval());
                const Eigen::Index n_moving_atoms = dof / 3;
                Eigen::VectorXd t_rigid(dof);
                const Eigen::Vector3d shift(0.37, -0.52, 0.29);
                for (Eigen::Index a = 0; a < n_moving_atoms; ++a) {
                    t_rigid.segment<3>(3 * a) = shift;
                }
                EXPECT_LT(chart.projectHorizontal(t_rigid, true).norm(),
                          1.0e-14);
                const Eigen::VectorXd u_h = chart.projectHorizontal(u, true);
                EXPECT_LT(
                    (chart.projectHorizontal(u + t_rigid, true) - u_h).norm(),
                    1.0e-14 * std::max(1.0, u_h.norm()));

                for (const double damping: {0.0, 0.05}) {
                    EXPECT_NEAR(
                        chart.metricInner(x, t_rigid, t_rigid, damping, true),
                        0.0, 1.0e-13);
                    const double gh_uv =
                        chart.metricInner(x, u, v, damping, true);
                    const double gh_vu =
                        chart.metricInner(x, v, u, damping, true);
                    const double gh_uv_shift =
                        chart.metricInner(x, u + t_rigid, v, damping, true);
                    EXPECT_LT(std::abs(gh_uv - gh_vu),
                              1.0e-13 * std::max(1.0, std::abs(gh_uv) +
                                                          std::abs(gh_vu)));
                    EXPECT_LT(
                        std::abs(gh_uv - gh_uv_shift),
                        1.0e-12 * std::max(1.0, std::abs(gh_uv) +
                                                    std::abs(gh_uv_shift)));

                    const Eigen::VectorXd gam_h_uv =
                        chart.christoffel(x, u, v, damping, true);
                    const Eigen::VectorXd gam_h_vu =
                        chart.christoffel(x, v, u, damping, true);
                    EXPECT_LT((gam_h_uv - gam_h_vu).norm(),
                              1.0e-12 * std::max(1.0, gam_h_uv.norm()));
                    Eigen::Vector3d gam_sum = Eigen::Vector3d::Zero();
                    for (Eigen::Index a = 0; a < n_moving_atoms; ++a) {
                        gam_sum += gam_h_uv.segment<3>(3 * a);
                    }
                    EXPECT_LT(gam_sum.norm(),
                              1.0e-12 * std::max(1.0, gam_h_uv.norm()));

                    const auto nc_h =
                        chart.normalCurvature(x, v, damping, true);
                    EXPECT_TRUE(std::isfinite(nc_h.kappa_normal) &&
                                nc_h.kappa_normal >= 0.0);
                    EXPECT_TRUE(std::isfinite(nc_h.acceleration_ratio) &&
                                nc_h.acceleration_ratio >= 0.0);
                }
            } else {
                EXPECT_FALSE(chart.supportsTranslationRemoval());
                EXPECT_THROW((void)chart.projectHorizontal(u, true),
                             std::invalid_argument);
                EXPECT_THROW((void)chart.metricInner(x, u, v, 0.0, true),
                             std::invalid_argument);
                EXPECT_THROW((void)chart.riemannianGradient(x, u, 0.0, true),
                             std::invalid_argument);
                EXPECT_THROW((void)chart.christoffel(x, u, v, 0.0, true),
                             std::invalid_argument);
                EXPECT_THROW((void)chart.normalCurvature(x, v, 0.0, true),
                             std::invalid_argument);
                EXPECT_THROW(
                    (void)chart.riemannianHessianVector(x, u, u, v, 0.0, true),
                    std::invalid_argument);
            }
        }
    };

    verify_chart(*morse_chart, x_full);
    verify_chart(*soap_chart, x_full);
    verify_chart(*frozen_morse_chart, x_frozen);
}

TEST(SpectralMaternPullbackKernelTest,
     RgdescPullbackKernelAnalyticAndRiemannianHvpMatchesFdAndIsMetricSymmetric)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;

    // 3-atom H2O anchor and 4 distinct training configurations (9 DOFs).
    Eigen::VectorXd anchor(9);
    anchor << 0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0;

    const double train_specs[4][4] = {
        {0.96, 0.96, 104.5, 0.00},
        {1.05, 0.93, 109.0, 0.14},
        {0.89, 1.04, 100.5, -0.16},
        {1.09, 1.02, 113.5, 0.21},
    };
    const Eigen::Index n = 4;
    const Eigen::Index dim = 9;
    Eigen::MatrixXd train(n, dim);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double r1 = train_specs[i][0];
        const double r2 = train_specs[i][1];
        const double theta =
            train_specs[i][2] * std::numbers::pi_v<double> / 180.0;
        const double tilt = train_specs[i][3];
        Eigen::VectorXd x(dim);
        x << 0.0, 0.0, 0.0, r1, 0.0, 0.0, r2 * std::cos(theta),
            r2 * std::sin(theta) * std::cos(tilt),
            r2 * std::sin(theta) * std::sin(tilt);
        train.row(i) = x.transpose();
    }

    // Non-training 3D distorted query configuration (all distances well inside
    // SOAP cutoff - smoothing_width = 3.5 A).
    Eigen::VectorXd x_q(dim);
    x_q << 0.04, -0.03, 0.02, 1.02, 0.06, -0.05, -0.26, 0.95, 0.10;

    Eigen::VectorXd alpha(n * (dim + 1));
    for (Eigen::Index i = 0; i < alpha.size(); ++i) {
        alpha(i) = std::sin(0.53 * static_cast<double>(i + 1)) +
                   0.30 * std::cos(0.37 * static_cast<double>(i));
    }

    Eigen::VectorXd u(dim);
    Eigen::VectorXd v(dim);
    u << 0.31, -0.22, 0.19, -0.27, 0.41, -0.18, 0.14, -0.35, 0.28;
    v << -0.19, 0.34, -0.25, 0.29, -0.16, 0.37, -0.23, 0.17, -0.31;

    // Exact SO(3) Rodrigues rotation matrix + nonzero 3D translation for E(3)
    // equivariance verification.
    const Eigen::Vector3d axis = Eigen::Vector3d(1.0, 2.0, -1.0).normalized();
    const double angle = 0.73;
    Eigen::Matrix3d k_skew;
    k_skew << 0.0, -axis.z(), axis.y(), axis.z(), 0.0, -axis.x(), -axis.y(),
        axis.x(), 0.0;
    const Eigen::Matrix3d rot =
        std::cos(angle) * Eigen::Matrix3d::Identity() +
        std::sin(angle) * k_skew +
        (1.0 - std::cos(angle)) * (axis * axis.transpose());
    ASSERT_TRUE(
        (rot.transpose() * rot).isApprox(Eigen::Matrix3d::Identity(), 1.0e-14));
    ASSERT_NEAR(rot.determinant(), 1.0, 1.0e-14);
    const Eigen::Vector3d trans(1.3, -0.8, 2.1);

    auto rotate_dof = [&](const Eigen::VectorXd& vec) {
        Eigen::VectorXd out(dim);
        for (Eigen::Index a = 0; a < 3; ++a) {
            out.segment<3>(3 * a) = rot * vec.segment<3>(3 * a);
        }
        return out;
    };
    auto rigid_transform = [&](const Eigen::VectorXd& pos) {
        Eigen::VectorXd out(dim);
        for (Eigen::Index a = 0; a < 3; ++a) {
            out.segment<3>(3 * a) = rot * pos.segment<3>(3 * a) + trans;
        }
        return out;
    };

    Eigen::MatrixXd train_rot(n, dim);
    for (Eigen::Index row = 0; row < n; ++row) {
        train_rot.row(row) =
            rigid_transform(train.row(row).transpose()).transpose();
    }
    Eigen::VectorXd alpha_rot = alpha;
    for (Eigen::Index row = 0; row < n; ++row) {
        for (Eigen::Index a = 0; a < 3; ++a) {
            Eigen::Vector3d wg_atom;
            for (Eigen::Index c = 0; c < 3; ++c) {
                wg_atom(c) = alpha((1 + 3 * a + c) * n + row);
            }
            const Eigen::Vector3d wg_rot = rot * wg_atom;
            for (Eigen::Index c = 0; c < 3; ++c) {
                alpha_rot((1 + 3 * a + c) * n + row) = wg_rot(c);
            }
        }
    }
    const Eigen::VectorXd x_q_rot = rigid_transform(x_q);
    const Eigen::VectorXd v_rot = rotate_dof(v);

    gpr::RgdescPullbackChart::SystemSpec spec;
    spec.anchor_positions = anchor;
    spec.atomic_numbers = {8, 1, 1};

    const auto morse_chart = gpr::RgdescPullbackChart::morse(spec);

    rgdesc_soap_config_t soap_cfg = rgdesc_soap_config_default();
    soap_cfg.cutoff = 4.0;
    soap_cfg.max_radial = 4u;
    soap_cfg.max_angular = 3u;
    soap_cfg.aggregation = RGDESC_AGG_PER_ATOM;
    soap_cfg.normalization = RGDESC_NORM_CONTRACTIVE_L2;
    const auto soap_chart = gpr::RgdescPullbackChart::soap(spec, soap_cfg);

    const std::vector<std::shared_ptr<const gpr::RgdescPullbackChart>> charts =
        {morse_chart, soap_chart};

    for (const auto& chart: charts) {
        for (const auto smooth:
             {Kernel::Smoothness::Matern52, Kernel::Smoothness::Matern72}) {
            for (const double residual_var: {0.0, 0.12}) {
                Kernel::Config cfg;
                cfg.magnitude_variance = 1.6;
                cfg.length_scale = 0.85;
                cfg.smoothness = smooth;
                cfg.residual_variance = residual_var;
                cfg.residual_length_scale = 1.1;

                const Kernel kernel(chart, cfg);
                if constexpr (gpr::RgdescPullbackChart::kHasSecondOrderApi) {
                    EXPECT_EQ(kernel.meanCurvature(),
                              gpr::KernelOperator::MeanCurvature::Exact);
                }

                // 1. Exact Cartesian GP HVP matches central FD of exact
                //    posterior gradient, is symmetric, and is E(3)-equivariant.
                Eigen::VectorXd hvp_v;
                Eigen::VectorXd hvp_u;
                ASSERT_TRUE(
                    kernel.meanHessianVector(train, alpha, x_q, v, hvp_v));
                ASSERT_TRUE(
                    kernel.meanHessianVector(train, alpha, x_q, u, hvp_u));

                const auto prep = kernel.prepareMeanHessian(train, alpha);
                ASSERT_TRUE(static_cast<bool>(prep));
                const auto at_pos = prep(x_q);
                ASSERT_TRUE(static_cast<bool>(at_pos));
                Eigen::VectorXd hvp_v_prep;
                ASSERT_TRUE(at_pos(v, hvp_v_prep));
                EXPECT_LT((hvp_v - hvp_v_prep).norm(),
                          1.0e-13 * std::max(1.0, hvp_v.norm()));

                const double h = adaptiveCentralFdStep(x_q, v);
                const Eigen::VectorXd fd_hvp =
                    (kernel.posteriorMeanGradient(x_q + h * v, train, alpha) -
                     kernel.posteriorMeanGradient(x_q - h * v, train, alpha)) /
                    (2.0 * h);
                EXPECT_LT((hvp_v - fd_hvp).norm(),
                          1.0e-7 * std::max(1.0, fd_hvp.norm()));

                const double euc_sym_tol =
                    chart->supportsSecondOrder() ? 1.0e-12 : 1.0e-9;
                const double euc_equiv_tol =
                    chart->supportsSecondOrder() ? 1.0e-11 : 1.0e-9;
                const double euc_sym_scale = std::max(
                    1.0, std::abs(u.dot(hvp_v)) + std::abs(v.dot(hvp_u)));
                EXPECT_LT(std::abs(u.dot(hvp_v) - v.dot(hvp_u)),
                          euc_sym_tol * euc_sym_scale);

                if (residual_var == 0.0) {
                    const Eigen::VectorXd grad_q =
                        kernel.posteriorMeanGradient(x_q, train, alpha);
                    const Eigen::VectorXd grad_q_rot =
                        kernel.posteriorMeanGradient(x_q_rot, train, alpha);
                    EXPECT_LT((grad_q_rot - rotate_dof(grad_q)).norm(),
                              1.0e-11 * std::max(1.0, grad_q.norm()));

                    Eigen::VectorXd hvp_v_rot;
                    ASSERT_TRUE(kernel.meanHessianVector(train, alpha, x_q_rot,
                                                         v_rot, hvp_v_rot));
                    EXPECT_LT((hvp_v_rot - rotate_dof(hvp_v)).norm(),
                              euc_equiv_tol * std::max(1.0, hvp_v.norm()));
                } else {
                    Eigen::VectorXd hvp_v_rot;
                    ASSERT_TRUE(kernel.meanHessianVector(
                        train_rot, alpha_rot, x_q_rot, v_rot, hvp_v_rot));
                    EXPECT_LT((hvp_v_rot - rotate_dof(hvp_v)).norm(),
                              euc_equiv_tol * std::max(1.0, hvp_v.norm()));
                }

                // 2. Exact Levi-Civita Riemannian GP HVP: metric symmetry,
                //    E(3) equivariance, translation-removal horizontal
                //    contract, and covariant derivative identity.
                if constexpr (gpr::RgdescPullbackChart::kHasSecondOrderApi) {
                    Eigen::VectorXd t_rigid(dim);
                    const Eigen::Vector3d t_shift(0.41, -0.33, 0.27);
                    for (Eigen::Index a = 0; a < 3; ++a) {
                        t_rigid.segment<3>(3 * a) = t_shift;
                    }

                    for (const bool remove_translation: {false, true}) {
                        for (const double damping: {0.0, 0.05}) {
                            const Eigen::VectorXd rhvp_v =
                                kernel.riemannianMeanHessianVector(
                                    x_q, v, train, alpha, damping,
                                    remove_translation);
                            const Eigen::VectorXd rhvp_u =
                                kernel.riemannianMeanHessianVector(
                                    x_q, u, train, alpha, damping,
                                    remove_translation);
                            ASSERT_EQ(rhvp_v.size(), dim);
                            ASSERT_EQ(rhvp_u.size(), dim);
                            EXPECT_TRUE(rhvp_v.allFinite());
                            EXPECT_TRUE(rhvp_u.allFinite());

                            const double lhs = chart->metricInner(
                                x_q, u, rhvp_v, damping, remove_translation);
                            const double rhs = chart->metricInner(
                                x_q, v, rhvp_u, damping, remove_translation);
                            EXPECT_LT(
                                std::abs(lhs - rhs),
                                1.0e-11 * std::max(1.0, std::abs(lhs) +
                                                            std::abs(rhs)));

                            const Eigen::VectorXd rhvp_v_rot =
                                (residual_var == 0.0)
                                    ? kernel.riemannianMeanHessianVector(
                                          x_q_rot, v_rot, train, alpha, damping,
                                          remove_translation)
                                    : kernel.riemannianMeanHessianVector(
                                          x_q_rot, v_rot, train_rot, alpha_rot,
                                          damping, remove_translation);
                            EXPECT_LT((rhvp_v_rot - rotate_dof(rhvp_v)).norm(),
                                      1.0e-10 * std::max(1.0, rhvp_v.norm()));

                            if (remove_translation) {
                                Eigen::Vector3d net_trans =
                                    Eigen::Vector3d::Zero();
                                for (Eigen::Index a = 0; a < 3; ++a) {
                                    net_trans += rhvp_v.segment<3>(3 * a);
                                }
                                EXPECT_LT(
                                    net_trans.norm(),
                                    1.0e-11 * std::max(1.0, rhvp_v.norm()));

                                const Eigen::VectorXd rhvp_t =
                                    kernel.riemannianMeanHessianVector(
                                        x_q, t_rigid, train, alpha, damping,
                                        true);
                                EXPECT_LT(rhvp_t.norm(), 1.0e-12);

                                const Eigen::VectorXd rhvp_v_shift =
                                    kernel.riemannianMeanHessianVector(
                                        x_q, v + t_rigid, train, alpha, damping,
                                        true);
                                EXPECT_LT(
                                    (rhvp_v_shift - rhvp_v).norm(),
                                    1.0e-11 * std::max(1.0, rhvp_v.norm()));
                            }
                        }

                        // Independent covariant derivative verification at
                        // fixed damping:
                        // Hess_{G_lambda} E[v_H] = D_{v_H} g_R + Gamma[v_H,
                        // g_R].
                        constexpr double kFixedDamping = 0.05;
                        auto rgrad_at = [&](const Eigen::VectorXd& pos) {
                            return chart->riemannianGradient(
                                pos,
                                kernel.posteriorMeanGradient(pos, train, alpha),
                                kFixedDamping, remove_translation);
                        };
                        const Eigen::VectorXd v_h =
                            chart->projectHorizontal(v, remove_translation);
                        const double h_r = adaptiveCentralFdStep(x_q, v_h);
                        const Eigen::VectorXd g_r = rgrad_at(x_q);
                        const Eigen::VectorXd dg_r_v =
                            (rgrad_at(x_q + h_r * v_h) -
                             rgrad_at(x_q - h_r * v_h)) /
                            (2.0 * h_r);
                        const Eigen::VectorXd cov_deriv =
                            dg_r_v + chart->christoffel(x_q, v_h, g_r,
                                                        kFixedDamping,
                                                        remove_translation);
                        const Eigen::VectorXd rhvp_fixed =
                            kernel.riemannianMeanHessianVector(
                                x_q, v, train, alpha, kFixedDamping,
                                remove_translation);
                        EXPECT_LT((rhvp_fixed - cov_deriv).norm(),
                                  1.0e-6 * std::max(1.0, rhvp_fixed.norm()));
                    }
                }
            }
        }
    }
}

// The kernel's OAS coefficient is PullbackMetric's coefficient on the same
// Jacobian: a free molecule, the same molecule with two frozen atoms, and a
// periodic cell. The sample count comes from rgdesc_oas_sample_count.
TEST(SpectralMaternPullbackKernelTest,
     OasRhoMatchesPullbackMetricForFreeFrozenAndPeriodic)
{
    Eigen::VectorXd positions(18);
    positions << 0.00, 0.00, 0.00, 1.10, 0.15, -0.05, -0.40, 1.25, 0.20, 0.30,
        -0.55, 1.40, 1.70, 0.90, 0.80, -0.80, -0.70, 0.95;
    const std::vector<int> species = {1, 1, 1, 1, 1, 1};
    const std::vector<std::uint32_t> species_u32(6, 1u);
    const std::vector<std::uint32_t> vocab = {1u};

    const auto compare = [&](const char* label, bool freeze_two, bool periodic) {
        gpr::RgdescPullbackChart::SystemSpec spec;
        spec.anchor_positions = positions;
        spec.atomic_numbers = species;
        std::vector<std::uint8_t> mask;
        if (freeze_two) {
            mask = {0u, 0u, 1u, 1u, 1u, 1u};
            spec.moving_mask = mask;
        }
        if (periodic) {
            spec.cell = Eigen::Matrix3d::Identity() * 30.0;
            spec.periodic = {true, true, true};
        }
        rgdesc_soap_config_t cfg = rgdesc_soap_config_default();
        cfg.cutoff = 5.0;
        cfg.max_radial = 3u;
        cfg.max_angular = 2u;
        cfg.gaussian_width = 0.4;
        cfg.aggregation = RGDESC_AGG_PER_ATOM;
        cfg.normalization = RGDESC_NORM_L2_UNIT;
        cfg.species_vocab = vocab.data();
        cfg.n_species = vocab.size();
        const auto chart = gpr::RgdescPullbackChart::soap(spec, cfg);
        ASSERT_TRUE(chart->valid()) << label;
        EXPECT_EQ(chart->atomCount(), 6) << label;
        EXPECT_EQ(chart->frozenAtomCount(), freeze_two ? 2 : 0) << label;
        EXPECT_EQ(chart->isPeriodic(), periodic) << label;

        gpr::SpectralMaternPullbackKernel::Config kernel_cfg;
        const gpr::SpectralMaternPullbackKernel kernel(chart, kernel_cfg);
        const double kernel_rho = kernel.anchorOasRho();
        ASSERT_TRUE(std::isfinite(kernel_rho)) << label;

        const rgdesc::SystemView system =
            periodic ? rgdesc::SystemView::orthorhombic(
                           std::span<const double>(positions.data(),
                                                   static_cast<std::size_t>(
                                                       positions.size())),
                           {30.0, 30.0, 30.0}, {true, true, true}, species_u32,
                           mask)
                     : rgdesc::SystemView::free(
                           std::span<const double>(positions.data(),
                                                   static_cast<std::size_t>(
                                                       positions.size())),
                           species_u32, mask);
        const auto plan = rgdesc::Plan::soap(cfg);
        const auto metric = rgdesc::PullbackMetric::create(
            plan, system, {}, {}, false, 0.0);
        ASSERT_TRUE(metric.oas_rho().has_value()) << label;
        const double metric_rho = *metric.oas_rho();
        EXPECT_NEAR(kernel_rho, metric_rho,
                    1.0e-8 * std::max(1.0, std::abs(metric_rho)))
            << label << " kernel " << kernel_rho << " metric " << metric_rho;
    };

    compare("free", false, false);
    compare("frozen", true, false);
    compare("periodic", false, true);
}
#endif  // GPR_HAS_RGDESC
