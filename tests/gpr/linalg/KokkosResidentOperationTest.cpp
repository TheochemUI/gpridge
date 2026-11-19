// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <vector>

#include "gpr/capi/gpr_optim_c.h"
#include "gpr/linalg/CholeskyUpdate.h"
#include "gpr/linalg/KokkosBackend.h"
#include "gpr/linalg/KokkosCalibration.h"
#include "gpr/linalg/KokkosMolecularPosterior.h"
#include "gpr/linalg/KokkosTransferBudget.h"
#include "gpr/optimization/GPMinimizer.h"
#include "gpr/potentials/AnalyticalPotentials.h"
#include "structures/Structures.h"

namespace {
using namespace gpr;
using gpr::linalg::kokkosFitScalarBytes;
using gpr::linalg::kokkosLooReportBytes;
using gpr::linalg::KokkosMolecularPosterior;
using gpr::linalg::KokkosPackLayout;
using gpr::linalg::kokkosPackLayout;
using gpr::linalg::KokkosTransferAuditStats;
using gpr::linalg::kokkosTransferAuditStats;
using gpr::linalg::resetKokkosTransferAuditStats;

bool hostMemory()
{
    return std::is_same_v<Kokkos::DefaultExecutionSpace::memory_space,
                          Kokkos::HostSpace>;
}

AtomsConfiguration configuration()
{
    AtomsConfiguration conf;
    conf.n_pt = 1;
    conf.pairtype = FieldMatrixi::Zero(1, 1);
    conf.atoms_mov.type = FieldMatrixIdx::Zero(1, 2);
    conf.atoms_mov.positions = Coord::Zero(1, 6);
    conf.atoms_froz_active.type.resize(1, 0);
    conf.atoms_froz_active.positions.resize(1, 0);
    return conf;
}

struct Observations {
    EigenMatrix rows;
    Eigen::VectorXd channels;
};

Observations observations()
{
    EigenMatrix points(2, 6);
    points << 0., 0., 0., 1.2, .2, -.1, .1, .2, -.3, 1.5, -.1, .4;
    Observations data{EigenMatrix(14, 6), Eigen::VectorXd(14)};
    for (int c = 0; c < 7; ++c) {
        data.rows.middleRows(2 * c, 2) = points;
        data.channels.segment(2 * c, 2).setConstant(c);
    }
    return data;
}

struct Feature {
    double q, jacobian;
};

Feature feature(const EigenMatrix& x, int row, int channel)
{
    const Eigen::Vector3d dr =
        x.row(row).head(3).transpose() - x.row(row).tail(3).transpose();
    const double radius = dr.norm();
    double slope = 0.;
    if (channel)
        slope = (channel <= 3 ? -1. : 1.) * dr((channel - 1) % 3) /
                (radius * radius * radius);
    return {1. / radius, slope};
}

EigenMatrix kernel(const Observations& left, const Observations& right,
                   double magnitude, double constant, double length)
{
    EigenMatrix result(left.rows.rows(), right.rows.rows());
    for (Eigen::Index i = 0; i < result.rows(); ++i)
        for (Eigen::Index j = 0; j < result.cols(); ++j) {
            const auto a = feature(left.rows, i, left.channels(i));
            const auto b = feature(right.rows, j, right.channels(j));
            const double delta = a.q - b.q, s = 1. / (length * length),
                         k = magnitude * std::exp(-delta * delta * s);
            if (left.channels(i) == 0 && right.channels(j) == 0)
                result(i, j) = k + constant;
            else if (right.channels(j) == 0)
                result(i, j) = -2 * k * delta * a.jacobian * s;
            else if (left.channels(i) == 0)
                result(i, j) = 2 * k * delta * b.jacobian * s;
            else
                result(i, j) = k * (2 * s - 4 * delta * delta * s * s) *
                               a.jacobian * b.jacobian;
        }
    return result;
}

// Host factorization: Cholesky of the sexpat kernel plus the separated
// constant nugget, then the rank-one constant update.
EigenMatrix hostFactor(const Observations& data, double magnitude,
                       double constant, double length, double nugget,
                       const Eigen::VectorXd& noise, double jitter)
{
    EigenMatrix base = kernel(data, data, magnitude, 0.0, length);
    base.diagonal().array() *= 1.0 + nugget;
    if (nugget != 0.0 && constant != 0.0) {
        for (Eigen::Index row = 0; row < base.rows(); ++row)
            if (data.channels(row) == 0.0) base(row, row) += nugget * constant;
    }
    if (noise.size() != 0) base.diagonal() += noise;
    base.diagonal().array() += jitter;
    Eigen::LLT<EigenMatrix> factor(base);
    EXPECT_EQ(factor.info(), Eigen::Success);
    EigenMatrix lower = factor.matrixL();
    Eigen::VectorXd update = Eigen::VectorXd::Zero(base.rows());
    const double amplitude = std::sqrt(constant);
    for (Eigen::Index row = 0; row < update.size(); ++row)
        if (data.channels(row) == 0.0) update(row) = amplitude;
    EXPECT_TRUE(gpr::linalg::rank_one_update_lower(lower, update));
    return lower;
}
template <class Rhs>
Rhs solveFactor(const EigenMatrix& lower, const Rhs& rhs)
{
    Rhs solved = rhs;
    lower.triangularView<Eigen::Lower>().solveInPlace(solved);
    lower.transpose().triangularView<Eigen::Upper>().solveInPlace(solved);
    return solved;
}
double nllOf(const EigenMatrix& lower, const Eigen::VectorXd& y)
{
    const Eigen::VectorXd whitened =
        lower.triangularView<Eigen::Lower>().solve(y);
    return lower.diagonal().array().log().sum() + 0.5 * whitened.squaredNorm() +
           0.5 * static_cast<double>(y.size()) *
               std::log(2.0 * std::acos(-1.0));
}

// Higham, Accuracy and Stability of Numerical Algorithms, theorem 10.3
// and the SPD solve bound in docs/design/linalg-backend.md section 7.
// gamma_k = k u / (1 - k u), u = eps/2.
double gammaFactor(int k)
{
    const double u = std::numeric_limits<double>::epsilon() / 2.0;
    return static_cast<double>(k) * u / (1.0 - static_cast<double>(k) * u);
}

void expectCrossing(const char* op, std::size_t up_calls, std::size_t up_bytes,
                    std::size_t down_calls, std::size_t down_bytes,
                    std::size_t internal_calls = 0,
                    std::size_t internal_bytes = 0)
{
    const KokkosTransferAuditStats audit = kokkosTransferAuditStats();
    EXPECT_EQ(audit.boundary_to_execution.calls, up_calls) << op;
    EXPECT_EQ(audit.boundary_to_execution.bytes, up_bytes) << op;
    EXPECT_EQ(audit.boundary_to_host.calls, down_calls) << op;
    EXPECT_EQ(audit.boundary_to_host.bytes, down_bytes) << op;
    EXPECT_EQ(audit.max_boundary_to_execution, up_calls == 0 ? 0 : up_bytes)
        << op;
    EXPECT_EQ(audit.max_boundary_to_host, down_calls == 0 ? 0 : down_bytes)
        << op;
    // Internal copies stay in execution memory. On a host-memory backend
    // they are host-to-host; on a device they are device-to-device.
    if (hostMemory()) {
        EXPECT_EQ(audit.mirror_create_calls, up_calls + down_calls) << op;
        EXPECT_EQ(audit.mirror_create_bytes, up_bytes + down_bytes) << op;
        EXPECT_EQ(audit.host_to_device.calls, 0u) << op;
        EXPECT_EQ(audit.device_to_host.calls, 0u) << op;
        EXPECT_EQ(audit.device_to_device.calls, 0u) << op;
        EXPECT_EQ(audit.host_to_host.calls,
                  up_calls + down_calls + internal_calls)
            << op;
        EXPECT_EQ(audit.host_to_host.bytes,
                  up_bytes + down_bytes + internal_bytes)
            << op;
    } else {
        EXPECT_EQ(audit.host_to_device.calls, up_calls) << op;
        EXPECT_EQ(audit.host_to_device.bytes, up_bytes) << op;
        EXPECT_EQ(audit.device_to_host.calls, down_calls) << op;
        EXPECT_EQ(audit.device_to_host.bytes, down_bytes) << op;
        EXPECT_EQ(audit.mirror_create_calls, 0u) << op;
        EXPECT_EQ(audit.device_to_device.calls, internal_calls) << op;
        EXPECT_EQ(audit.device_to_device.bytes, internal_bytes) << op;
    }
}

KokkosPackLayout fitPack()
{
    return kokkosPackLayout(1, 14, 6, 1);
}

struct Fit {
    KokkosMolecularPosterior model;
    Observations data;
    Eigen::VectorXd y, noise, lengths;
    double magnitude = 1.7, constant = 0.3, nugget = 1e-7, jitter = 1e-8;
    explicit Fit(AtomsConfiguration conf)
        : model(std::move(conf)),
          data(observations()),
          y(Eigen::VectorXd::LinSpaced(14, -.2, .3)),
          noise(Eigen::VectorXd::LinSpaced(14, .02, .04)),
          lengths(Eigen::VectorXd::Constant(1, .9))
    {
    }
    double condition()
    {
        return model.condition(data.rows, data.channels, y, noise, lengths,
                               magnitude, constant, nugget, jitter);
    }
};
}  // namespace

TEST(KokkosResidentOperation, FitPredictVarianceGradientLooAndSolve)
{
    Fit fit(configuration());
    resetKokkosTransferAuditStats();
    const double nll = fit.condition();
    ASSERT_TRUE(std::isfinite(nll));
    ASSERT_TRUE(fit.model.valid());
    const auto pack = fitPack();
    expectCrossing("fit", 1, static_cast<std::size_t>(pack.nbytes), 1,
                   kokkosFitScalarBytes());

    const EigenMatrix lower =
        hostFactor(fit.data, fit.magnitude, fit.constant, fit.lengths(0),
                   fit.nugget, fit.noise, fit.jitter);
    const double reference_nll = nllOf(lower, fit.y);
    const Eigen::VectorXd alpha = solveFactor(lower, fit.y);
    EigenMatrix covariance =
        kernel(fit.data, fit.data, fit.magnitude, fit.constant, fit.lengths(0));
    covariance.diagonal().array() *= 1.0 + fit.nugget;
    covariance.diagonal() += fit.noise;
    covariance.diagonal().array() += fit.jitter;
    const Eigen::SelfAdjointEigenSolver<EigenMatrix> eig(covariance);
    const double kappa =
        eig.eigenvalues().maxCoeff() / eig.eigenvalues().minCoeff();
    const int n = 14;
    // n * eps * ||x|| is the noise of n rounded terms in the solution.
    // gamma_n * kappa * ||x|| is about 120 times that noise here, and the
    // generic product 2 gamma_{3n+1} kappa ||x|| is wider still. Twice the
    // noise covers the rank-one factor's disagreement with Eigen.
    const double higham = 2.0 * gammaFactor(3 * n + 1) * kappa * alpha.norm();
    const double noise = static_cast<double>(n) *
                         std::numeric_limits<double>::epsilon() * alpha.norm();
    const double solve_tol = 2.0 * noise;
    EXPECT_LT(solve_tol, higham);
    const double solve_error = (fit.model.downloadAlpha() - alpha).norm();
    EXPECT_LE(solve_error, solve_tol);
    EXPECT_LE(std::abs(nll - reference_nll),
              gammaFactor(2 * n) * (std::abs(reference_nll) + 1.0));

    resetKokkosTransferAuditStats();
    EXPECT_EQ(fit.condition(), nll);
    expectCrossing("identical refit", 0, 0, 0, 0);

    const auto query = kokkosPackLayout(3, 14, 6, 0);
    resetKokkosTransferAuditStats();
    Eigen::VectorXd mean;
    fit.model.predict(fit.data.rows, fit.data.channels, &mean, nullptr);
    // The cross matrix is copied into the solve workspace inside
    // execution memory. That copy is not a boundary crossing.
    expectCrossing("predict mean", 1, static_cast<std::size_t>(query.nbytes), 1,
                   14 * sizeof(double), 1, 14 * 14 * sizeof(double));
    const EigenMatrix cross =
        kernel(fit.data, fit.data, fit.magnitude, fit.constant, fit.lengths(0));
    EXPECT_LE((mean - cross.transpose() * alpha).norm(), solve_tol);

    resetKokkosTransferAuditStats();
    Eigen::VectorXd again;
    fit.model.predict(fit.data.rows, fit.data.channels, &again, nullptr);
    expectCrossing("cached predict", 0, 0, 1, 14 * sizeof(double));
    EXPECT_EQ((again - mean).norm(), 0.0);

    resetKokkosTransferAuditStats();
    Eigen::VectorXd variance;
    fit.model.predict(fit.data.rows, fit.data.channels, nullptr, &variance);
    expectCrossing("variance", 0, 0, 1, 14 * sizeof(double));
    const Eigen::VectorXd expected_variance =
        cross.diagonal() - (cross.array() * solveFactor(lower, cross).array())
                               .colwise()
                               .sum()
                               .transpose()
                               .matrix();
    EXPECT_LE((variance - expected_variance).norm(), solve_tol);

    resetKokkosTransferAuditStats();
    const Eigen::VectorXd gradient = fit.model.gradient();
    expectCrossing("nlml gradient", 0, 0, 1,
                   static_cast<std::size_t>(gradient.size()) * sizeof(double));
    EXPECT_EQ(gradient.size(), 2);
    EXPECT_TRUE(gradient.allFinite());

    resetKokkosTransferAuditStats();
    const auto report = fit.model.leaveOneOut(0.9, 1.0);
    expectCrossing("loo", 0, 0, 1, kokkosLooReportBytes());
    EXPECT_EQ(report.components, 14u);
    EXPECT_GT(report.calibration_scale, 0.0);
    EXPECT_GE(fit.model.cachedCalibration(), 1.0);

    resetKokkosTransferAuditStats();
    const Eigen::VectorXd shifted = fit.y.array() + 0.2;
    fit.model.setTargets(shifted);
    const auto targets = kokkosPackLayout(7, 14, 0, 0);
    expectCrossing("target refresh", 1,
                   static_cast<std::size_t>(targets.nbytes), 0, 0);

    resetKokkosTransferAuditStats();
    const EigenMatrix rhs = EigenMatrix::Identity(14, 1);
    const EigenMatrix solved = fit.model.factorHandle()->solve(rhs);
    expectCrossing("operator solve", 1, 14 * sizeof(double), 1,
                   14 * sizeof(double));
    EXPECT_LE((solved - solveFactor(lower, rhs)).norm(), solve_tol);
    EXPECT_EQ(fit.model.factorHandle()->transferStats().factor_uploads, 0u);
}

TEST(KokkosResidentOperation, HyperparameterStepAppendCurvatureAndHessian)
{
    Fit fit(configuration());
    ASSERT_TRUE(std::isfinite(fit.condition()));
    resetKokkosTransferAuditStats();
    fit.magnitude = 1.85;
    const double stepped = fit.condition();
    ASSERT_TRUE(std::isfinite(stepped));
    const auto hyper = kokkosPackLayout(2, 0, 0, 1);
    expectCrossing("optimizer step", 1, static_cast<std::size_t>(hyper.nbytes),
                   1, kokkosFitScalarBytes());

    Observations extended{EigenMatrix(21, 6), Eigen::VectorXd(21)};
    extended.rows.topRows(14) = fit.data.rows;
    extended.channels.head(14) = fit.data.channels;
    const Eigen::RowVectorXd point =
        (Eigen::RowVectorXd(6) << -.1, .2, .1, 1.7, .3, -.2).finished();
    for (int c = 0; c < 7; ++c) {
        extended.rows.row(14 + c) = point;
        extended.channels(14 + c) = c;
    }
    Eigen::VectorXd targets = Eigen::VectorXd::LinSpaced(21, -.2, .4);
    targets.head(14) = fit.y;
    // The prefix noise must match the resident witness.
    Eigen::VectorXd noise(21);
    noise.head(14) = fit.noise;
    noise.tail(7).setConstant(0.03);
    resetKokkosTransferAuditStats();
    const double appended = fit.model.condition(
        extended.rows, extended.channels, targets, noise, fit.lengths,
        fit.magnitude, fit.constant, 0.0, fit.jitter, true);
    // Nugget must be zero to border. The first fit used a nugget, so this
    // append is refused and must not upload.
    EXPECT_FALSE(std::isfinite(appended));
    expectCrossing("refused append", 0, 0, 0, 0);

    Fit border(configuration());
    border.nugget = 0.0;
    ASSERT_TRUE(std::isfinite(border.condition()));
    resetKokkosTransferAuditStats();
    const double accepted = border.model.condition(
        extended.rows, extended.channels, targets, noise, border.lengths,
        border.magnitude, border.constant, 0.0, border.jitter, true);
    ASSERT_TRUE(std::isfinite(accepted));
    const auto tail = kokkosPackLayout(4, 7, 6, 0);
    // Bordering copies the cross block and the Schur complement inside
    // execution memory. Neither copy is a boundary crossing.
    const std::size_t border_internal = (14 * 7 + 7 * 7) * sizeof(double);
    expectCrossing("append", 1, static_cast<std::size_t>(tail.nbytes), 1,
                   kokkosFitScalarBytes(), 2, border_internal);

    Eigen::VectorXd mutable_direction(2);
    mutable_direction << 0.2, -0.1;
    resetKokkosTransferAuditStats();
    const double curvature =
        border.model.directionalCurvature(mutable_direction);
    ASSERT_TRUE(std::isfinite(curvature));
    const auto direction_pack =
        kokkosPackLayout(5, static_cast<int>(mutable_direction.size()), 0, 0);
    expectCrossing("curvature", 1,
                   static_cast<std::size_t>(direction_pack.nbytes), 1,
                   sizeof(double));

    Eigen::VectorXd position = extended.rows.row(0).transpose();
    Eigen::VectorXd step = Eigen::VectorXd::Constant(6, 1e-3);
    Eigen::VectorXd action;
    resetKokkosTransferAuditStats();
    ASSERT_TRUE(border.model.meanHessianAction(position, step, 1.0, action));
    const auto hessian = kokkosPackLayout(6, 1, 6, 0);
    expectCrossing("hessian action", 1,
                   static_cast<std::size_t>(hessian.nbytes), 1,
                   6 * sizeof(double));
    EXPECT_EQ(action.size(), 6);
    EXPECT_TRUE(action.allFinite());

    // Second derivative of a fresh NLML along one log-parameter direction.
    // The device value has no host prior.
    Fit probe(configuration());
    probe.nugget = 0.0;
    ASSERT_TRUE(std::isfinite(probe.condition()));
    const double center = probe.model.cachedObjective();
    Eigen::VectorXd dir(2);
    dir << 0.2, -0.1;
    const double probe_curvature = probe.model.directionalCurvature(dir);
    const double h = 1e-4;
    const auto shifted = [&](double sign) {
        const double magnitude = probe.magnitude * std::exp(sign * h * dir(0));
        Eigen::VectorXd lengths = probe.lengths;
        lengths(0) *= std::exp(sign * h * dir(1));
        return probe.model.condition(probe.data.rows, probe.data.channels,
                                     probe.y, probe.noise, lengths, magnitude,
                                     probe.constant, 0.0, probe.jitter, false);
    };
    const double plus = shifted(1.0);
    const double minus = shifted(-1.0);
    const double finite = (plus - 2.0 * center + minus) / (h * h);
    // Eigen's own objective, not this one-sided probe. The allowance has
    // to sit under the (0,1), (1,1) and (1,2) information entries.
    const auto eigen_objective = [&](double log_magnitude, double log_length,
                                     double log_noise) {
        const double magnitude = probe.magnitude * std::exp(log_magnitude);
        Eigen::VectorXd lengths = probe.lengths;
        lengths(0) *= std::exp(log_length);
        const Eigen::VectorXd noise = probe.noise * std::exp(log_noise);
        return nllOf(hostFactor(probe.data, magnitude, probe.constant,
                                lengths(0), 0.0, noise, probe.jitter),
                     probe.y);
    };
    const auto hessian_entry = [&](int row, int column, double delta) {
        auto at = [&](double row_sign, double column_sign) {
            return eigen_objective(
                row == 0 ? row_sign * delta : 0.0,
                row == 1 || column == 1 ? ((row == 1 ? row_sign : 0.0) +
                                           (column == 1 ? column_sign : 0.0)) *
                                              delta
                                        : 0.0,
                row == 2 || column == 2 ? ((row == 2 ? row_sign : 0.0) +
                                           (column == 2 ? column_sign : 0.0)) *
                                              delta
                                        : 0.0);
        };
        if (row == column) {
            Eigen::Vector3d step_vector = Eigen::Vector3d::Zero();
            step_vector(row) = delta;
            const double center_value = eigen_objective(0.0, 0.0, 0.0);
            return (eigen_objective(step_vector(0), step_vector(1),
                                    step_vector(2)) -
                    2.0 * center_value +
                    eigen_objective(-step_vector(0), -step_vector(1),
                                    -step_vector(2))) /
                   (delta * delta);
        }
        return (at(1.0, 1.0) - at(1.0, -1.0) - at(-1.0, 1.0) + at(-1.0, -1.0)) /
               (4.0 * delta * delta);
    };
    const double fine_step = 1e-4;
    const double coarse_step = 2e-4;
    double difference = 0.0;
    Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
    for (int row = 0; row < 3; ++row)
        for (int column = row; column < 3; ++column) {
            const double fine = hessian_entry(row, column, fine_step);
            const double wide = hessian_entry(row, column, coarse_step);
            information(row, column) = information(column, row) = fine;
            difference = std::max(difference, std::abs(fine - wide));
        }
    // Twice the gap between the 1e-4 and 2e-4 Eigen steps. The factor has
    // to stay under the (0,1), (1,1) and (1,2) information entries.
    const double allowance = 2.0 * difference;
    ASSERT_TRUE(std::isfinite(probe.condition()));
    for (const int row: {0, 1})
        for (const int column: {1, 2}) {
            if (column < row) continue;
            EXPECT_LT(allowance, std::abs(information(row, column)))
                << "entry " << row << "," << column;
            Eigen::VectorXd direction = Eigen::VectorXd::Zero(3);
            direction(row) = 1.0;
            direction(column) = 1.0;
            const double mixed = probe.model.directionalCurvature(direction);
            const double predicted = direction.dot(information * direction);
            EXPECT_NEAR(mixed, predicted, allowance)
                << "entry " << row << "," << column;
        }
    EXPECT_NEAR(probe_curvature, finite, allowance);
}

TEST(KokkosResidentOperation, RepeatsAreBitIdentical)
{
    const auto once = [] {
        Fit fit(configuration());
        EXPECT_TRUE(std::isfinite(fit.condition()));
        Eigen::VectorXd mean, variance;
        fit.model.predict(fit.data.rows, fit.data.channels, &mean, &variance);
        Eigen::VectorXd packed(2 + mean.size() + variance.size());
        packed(0) = fit.model.gradient()(0);
        packed(1) = fit.model.gradient()(1);
        packed.segment(2, mean.size()) = mean;
        packed.tail(variance.size()) = variance;
        return packed;
    };
    const Eigen::VectorXd first = once();
    const Eigen::VectorXd second = once();
    ASSERT_EQ(first.size(), second.size());
    for (Eigen::Index i = 0; i < first.size(); ++i)
        EXPECT_EQ(first(i), second(i)) << i;
    // Stable text for the cross-process thread-count comparison.
    if (std::getenv("GPR_RESIDENT_DIGEST") != nullptr) {
        std::printf("RESIDENT_DIGEST");
        for (Eigen::Index i = 0; i < first.size(); ++i)
            std::printf(" %.17g", first(i));
        std::printf("\n");
    }
}

TEST(KokkosResidentOperation, LennardJonesMinimizeStaysInsideExecutionMemory)
{
    gpr::AtomsConfiguration atoms;
    atoms.atoms_mov.type.resize(1, 2);
    atoms.atoms_mov.type.setConstant(0);
    atoms.pairtype.resize(1, 1);
    atoms.pairtype(0, 0) = 0;
    atoms.n_pt = 1;
    Eigen::VectorXd start(6);
    start << 0.0, 0.0, 0.0, 1.3, 0.05, -0.02;
    gpr::optim::MinimizationConfig config;
    config.max_iter = 2;
    config.max_oracle_calls = 6;
    config.gp_train_iter = 4;
    config.n_initial_perturb = 1;
    config.conv_tol = 1e-2;
    config.verbose = false;
    config.seed = 1;
    const auto oracle = [](const Eigen::VectorXd& x) {
        const std::vector<double> coords(x.data(), x.data() + x.size());
        const auto [energy, gradient] =
            gpr::potentials::lj_energy_gradient(coords, 1.0, 1.0);
        return std::pair<double, Eigen::VectorXd>{
            energy, Eigen::Map<const Eigen::VectorXd>(gradient.data(),
                                                      gradient.size())};
    };
    resetKokkosTransferAuditStats();
    const auto result = gpr::optim::gp_minimize(oracle, start, atoms, config);
    const auto audit = kokkosTransferAuditStats();
    EXPECT_GT(result.oracle_calls, 0);
    EXPECT_TRUE(std::isfinite(result.e_final));
    // Pinned on the OpenMP host backend for this budget. The largest
    // upload is one observation pack (1688 bytes is not a square factor)
    // and the largest download is the 7-double LOO report.
    EXPECT_EQ(audit.boundary_to_execution.calls, 59u);
    EXPECT_EQ(audit.boundary_to_execution.bytes, 10568u);
    // Two target refreshes each download the calibration scale (8 bytes)
    // after the shortcut. The largest download is still the LOO report.
    EXPECT_EQ(audit.boundary_to_host.calls, 88u);
    EXPECT_EQ(audit.boundary_to_host.bytes, 1408u);
    EXPECT_EQ(audit.max_boundary_to_execution, 1688u);
    EXPECT_EQ(audit.max_boundary_to_host, 56u);
    if (hostMemory()) {
        // Eight of the mirrors are the pair-index views created with each
        // posterior. They are not boundary crossings.
        EXPECT_EQ(audit.mirror_create_calls, 155u);
        EXPECT_EQ(audit.mirror_create_bytes, 12128u);
        EXPECT_EQ(audit.host_to_host.calls, 149u);
        EXPECT_EQ(audit.host_to_host.bytes, 13936u);
        EXPECT_EQ(audit.device_to_host.calls, 0u);
        EXPECT_EQ(audit.host_to_device.calls, 0u);
    }
    const auto square = [](std::size_t bytes) {
        if (bytes % sizeof(double) != 0) return false;
        const auto n2 = bytes / sizeof(double);
        const auto n = static_cast<std::size_t>(std::lround(std::sqrt(n2)));
        return n >= 7 && n * n == n2;
    };
    EXPECT_FALSE(square(audit.max_boundary_to_execution));
    EXPECT_FALSE(square(audit.max_boundary_to_host));
}

void ljOracle(int n_coords, const double* positions, double* energy,
              double* gradient, void*)
{
    const std::vector<double> coords(positions, positions + n_coords);
    const auto [value, force] =
        gpr::potentials::lj_energy_gradient(coords, 1.0, 1.0);
    *energy = value;
    std::copy(force.begin(), force.end(), gradient);
}

void ljForce(long n_atoms, const double* positions, const int*, double* force,
             double* energy, double*, const double*, void*)
{
    const auto n = static_cast<std::size_t>(3 * n_atoms);
    const std::vector<double> coords(positions, positions + n);
    const auto [value, gradient] =
        gpr::potentials::lj_energy_gradient(coords, 1.0, 1.0);
    *energy = value;
    for (std::size_t i = 0; i < n; ++i)
        force[i] = -gradient[i];
}

void expectSearch(std::size_t up_calls, std::size_t up_bytes,
                  std::size_t down_calls, std::size_t down_bytes,
                  std::size_t max_up, std::size_t max_down,
                  std::size_t mirror_calls, std::size_t mirror_bytes,
                  std::size_t host_calls, std::size_t host_bytes)
{
    const auto audit = kokkosTransferAuditStats();
    EXPECT_EQ(audit.boundary_to_execution.calls, up_calls);
    EXPECT_EQ(audit.boundary_to_execution.bytes, up_bytes);
    EXPECT_EQ(audit.boundary_to_host.calls, down_calls);
    EXPECT_EQ(audit.boundary_to_host.bytes, down_bytes);
    EXPECT_EQ(audit.max_boundary_to_execution, max_up);
    EXPECT_EQ(audit.max_boundary_to_host, max_down);
    // A training kernel for one geometry is 7x7 doubles. Nothing
    // downloaded reaches that. The largest upload is an observation
    // pack (condition's uploadBytes), which can land on a square
    // number of doubles without being a factor.
    EXPECT_LT(audit.max_boundary_to_host, 7 * 7 * sizeof(double));
    if (hostMemory()) {
        EXPECT_EQ(audit.mirror_create_calls, mirror_calls);
        EXPECT_EQ(audit.mirror_create_bytes, mirror_bytes);
        EXPECT_EQ(audit.host_to_host.calls, host_calls);
        EXPECT_EQ(audit.host_to_host.bytes, host_bytes);
        EXPECT_EQ(audit.host_to_device.calls, 0u);
        EXPECT_EQ(audit.device_to_host.calls, 0u);
    }
}

TEST(KokkosResidentOperation, LennardJonesNebAndDimerStayInsideExecutionMemory)
{
    const double reactant[6] = {0.0, 0.0, 0.0, 1.05, 0.0, 0.0};
    const double product[6] = {0.0, 0.0, 0.0, 2.20, 0.0, 0.0};
    auto* atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    auto model = gpr_model_config_defaults();
    model.max_iter = 2;
    auto neb = gpr_neb_config_defaults();
    neb.mode = GPR_NEB_GP_OIE;
    neb.max_outer_iter = 1;
    neb.conv_tol = 10.0;
    neb.verbose = 0;
    neb.climbing_image = 0;
    neb.use_idpp = 0;
    resetKokkosTransferAuditStats();
    auto* band = gpr_neb_search_gp(ljOracle, nullptr, atoms, &model, reactant,
                                   product, 6, 1, &neb);
    expectSearch(31, 7816, 39, 696, 1688, 56, 78, 8664, 71, 9296);
    ASSERT_NE(band, nullptr) << gpr_last_error();
    gpr_neb_report_t report{};
    report.struct_size = sizeof(report);
    EXPECT_EQ(gpr_neb_result_report(band, &report), 0);
    EXPECT_GT(report.oracle_calls, 0);
    gpr_neb_result_destroy(band);

    auto dimer = gpr_dimer_config_defaults();
    dimer.num_bigiter = 1;
    dimer.num_iter = 1;
    dimer.num_iter_initrot = 0;
    dimer.gp_max_iter = 2;
    dimer.report_level = 0;
    const double orient[6] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    double saddle[6] = {};
    double energy = 0.0;
    int force_calls = 0;
    int gp_calls = 0;
    resetKokkosTransferAuditStats();
    const int status = gpr_dimer_search(
        ljForce, nullptr, atoms, reactant, orient, &dimer, nullptr, nullptr,
        nullptr, 0, saddle, &energy, nullptr, nullptr, &force_calls, &gp_calls);
    expectSearch(18, 4556, 24, 576, 1152, 112, 46, 5208, 44, 7484);
    EXPECT_EQ(status, 0) << gpr_last_error();
    EXPECT_GT(force_calls, 0);
    gpr_atoms_destroy(atoms);
}

TEST(KokkosResidentOperation,
     BlockPrecisionCertifiesWhenTheDiagonalBoundDoesNot)
{
    constexpr int n = 160;
    Eigen::MatrixXd factor = Eigen::MatrixXd::Zero(n, n);
    Eigen::VectorXd alpha = Eigen::VectorXd::Ones(n);
    for (int i = 0; i < n; ++i) {
        factor(i, i) = 1.0;
        if (i + 1 < n && (i % gpr::linalg::kokkos_calibration_block) !=
                             gpr::linalg::kokkos_calibration_block - 1)
            factor(i + 1, i) = 2.0;
    }
    const int stride = static_cast<int>(factor.outerStride());
    EXPECT_FALSE(gpr::linalg::kokkos_diagonal_certifies(factor.data(), stride,
                                                        alpha.data(), n));
    EXPECT_TRUE(gpr::linalg::kokkos_block_precision_certifies(
        factor.data(), stride, alpha.data(), n));
    EXPECT_FALSE(gpr::linalg::kokkos_block_precision_certifies(
        factor.data(), stride, alpha.data(), 14));
}

TEST(KokkosResidentOperation, RefreshUsesThePrecisionShortcut)
{
    Fit fit(configuration());
    ASSERT_TRUE(std::isfinite(fit.condition()));
    const Eigen::VectorXd alpha = fit.model.downloadAlpha();
    const EigenMatrix factor = fit.model.downloadFactor();
    const int n = static_cast<int>(alpha.size());
    const int stride = static_cast<int>(factor.outerStride());
    const bool diagonal = gpr::linalg::kokkos_diagonal_certifies(
        factor.data(), stride, alpha.data(), n);
    const bool bounds = gpr::linalg::kokkos_block_precision_certifies(
        factor.data(), stride, alpha.data(), n);
    resetKokkosTransferAuditStats();
    const double scale = fit.model.refreshCalibration();
    expectCrossing("calibration refresh", 0, 0, 1, sizeof(double));
    if (diagonal || bounds) {
        EXPECT_DOUBLE_EQ(scale, 1.0);
    } else {
        const Eigen::VectorXd inverse = fit.model.downloadInverseDiagonal();
        double median_source = 0.0;
        std::vector<double> scores(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i)
            scores[static_cast<std::size_t>(i)] =
                alpha(i) * alpha(i) / inverse(i);
        std::sort(scores.begin(), scores.end());
        const double median =
            (n % 2 == 1) ? scores[static_cast<std::size_t>(n / 2)]
                         : 0.5 * (scores[static_cast<std::size_t>(n / 2 - 1)] +
                                  scores[static_cast<std::size_t>(n / 2)]);
        median_source = median / gpr::linalg::kokkos_chi_square_median;
        if (!(median_source > 1.0)) median_source = 1.0;
        EXPECT_DOUBLE_EQ(scale, median_source);
    }
}
