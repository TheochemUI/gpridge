// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "RestoreLinalgThreads.h"
#include "gpr/capi/gpridge_c.h"
#include "gpr/linalg/CholeskyUpdate.h"
#include "gpr/linalg/KokkosBackend.h"
#include "gpr/linalg/KokkosDeviceOps.h"
#include "gpr/linalg/KokkosMolecularPosterior.h"
#include "gpr/linalg/KokkosWorkspace.h"
#include "gpr/ml/gp/StableBasis.h"
#include "gpr/optimization/GPMinimizer.h"
#include "gpr/potentials/AnalyticalPotentials.h"
#include "structures/Structures.h"

namespace {
using namespace gpr;
using gpr::linalg::KokkosMolecularPosterior;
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
    EXPECT_LE(audit.max_boundary_to_execution, up_calls == 0 ? 0 : up_bytes)
        << op;
    EXPECT_LE(audit.max_boundary_to_host, down_calls == 0 ? 0 : down_bytes)
        << op;
    // On host execution memory every counted copy is host-to-host: the
    // crossings as mirrors, plus the copies that stay in execution memory.
    // A device hop would be a silent move out of that memory.
    if (hostMemory()) {
        EXPECT_EQ(audit.host_to_device.calls, 0u) << op;
        EXPECT_EQ(audit.device_to_host.calls, 0u) << op;
        EXPECT_EQ(audit.device_to_device.calls, 0u) << op;
        EXPECT_EQ(audit.mirror_create_calls, up_calls + down_calls) << op;
        EXPECT_EQ(audit.mirror_create_bytes, up_bytes + down_bytes) << op;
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
    // Measured on Kokkos OpenMP HostSpace. Up: the coordinates, targets,
    // noise and length, then the 56-byte channel and geometry maps. Down:
    // the descriptor and factor status words and the two NLL scalars, plus
    // one 4-byte devInfo word from cuSOLVER/rocSOLVER on device memory.
    const std::size_t potrf_info_calls = hostMemory() ? 0 : 1;
    const std::size_t potrf_info_bytes = hostMemory() ? 0 : sizeof(int);
    expectCrossing("fit", 6, 440, 3 + potrf_info_calls, 24 + potrf_info_bytes);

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
    // Nothing is uploaded again; the NLL scalars still come back.
    expectCrossing("identical refit", 0, 0, 1, 16);

    resetKokkosTransferAuditStats();
    Eigen::VectorXd mean;
    fit.model.predict(fit.data.rows, fit.data.channels, &mean, nullptr);
    // Up: the coordinates and the query's channel and geometry maps. Down:
    // the mean and the descriptor status. A mean without a variance does
    // not copy the cross matrix into a solve workspace.
    expectCrossing("predict mean", 3, 208, 2, 14 * sizeof(double) + 4);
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
    // Variance copies the cross matrix into the solve workspace. That copy
    // stays in execution memory.
    expectCrossing("variance", 0, 0, 1, 14 * sizeof(double), 1,
                   14 * 14 * sizeof(double));
    const Eigen::VectorXd expected_variance =
        cross.diagonal() - (cross.array() * solveFactor(lower, cross).array())
                               .colwise()
                               .sum()
                               .transpose()
                               .matrix();
    EXPECT_LE((variance - expected_variance).norm(), solve_tol);

    resetKokkosTransferAuditStats();
    const Eigen::VectorXd gradient = fit.model.gradient();
    // Down: the three contraction entries. The row-index table is filled
    // inside execution memory: 2 geometries by 7 channels of int64.
    expectCrossing("nlml gradient", 0, 0, 1, 24, 1,
                   2 * 7 * sizeof(std::int64_t));
    EXPECT_EQ(gradient.size(), 2);
    EXPECT_TRUE(gradient.allFinite());

    resetKokkosTransferAuditStats();
    const Eigen::VectorXd shifted = fit.y.array() + 0.2;
    fit.model.setTargets(shifted);
    expectCrossing("target refresh", 1, 112, 0, 0);

    resetKokkosTransferAuditStats();
    const EigenMatrix rhs = EigenMatrix::Identity(14, 1);
    const EigenMatrix solved = fit.model.factorHandle()->solve(rhs);
    expectCrossing("operator solve", 1, 14 * sizeof(double), 1,
                   14 * sizeof(double));
    EXPECT_LE((solved - solveFactor(lower, rhs)).norm(), higham);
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
    // Up: the new magnitude. Down: the factor status and the NLL scalars,
    // plus the device potrf devInfo word when executing on a GPU.
    const std::size_t potrf_info_calls = hostMemory() ? 0 : 1;
    const std::size_t potrf_info_bytes = hostMemory() ? 0 : sizeof(int);
    expectCrossing("optimizer step", 1, 8, 2 + potrf_info_calls,
                   20 + potrf_info_bytes);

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
    // Up: the three input views plus the new rows' channel and geometry
    // maps. Down: the status words and the NLL scalars. The bordered factor
    // is assembled from the resident one inside execution memory.
    expectCrossing("append", 5, 648, 4 + potrf_info_calls,
                   40 + potrf_info_bytes, 3, 1232);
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

void ljOracle(int n_coords, const double* positions, double* energy,
              double* gradient, void*)
{
    const std::vector<double> coords(positions, positions + n_coords);
    const auto [value, force] =
        gpr::potentials::lj_energy_gradient(coords, 1.0, 1.0);
    *energy = value;
    std::copy(force.begin(), force.end(), gradient);
}

// The default search, with HS-SVD on: the configuration the library ships.
TEST(KokkosResidentOperation, HssvdSearchLoopStaysInExecutionMemory)
{
    const double reactant[6] = {0.0, 0.0, 0.0, 1.05, 0.0, 0.0};
    const double product[6] = {0.0, 0.0, 0.0, 2.20, 0.0, 0.0};
    auto* atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    auto model = gpr_model_config_defaults();
    model.max_iter = 2;
    auto neb = gpr_neb_config_defaults();
    neb.mode = GPR_NEB_GP_OIE;
    neb.max_outer_iter = 2;
    neb.conv_tol = 10.0;
    neb.verbose = 0;
    neb.climbing_image = 0;
    neb.use_idpp = 0;
    resetKokkosTransferAuditStats();
    auto* band = gpr_neb_search_gp(ljOracle, nullptr, atoms, &model, reactant,
                                   product, 6, 1, &neb);
    ASSERT_NE(band, nullptr) << gpr_last_error();
    gpr_neb_report_t report{};
    report.struct_size = sizeof(report);
    EXPECT_EQ(gpr_neb_result_report(band, &report), 0);
    EXPECT_GT(report.oracle_calls, 0);
    const auto audit = kokkosTransferAuditStats();
    // On host execution memory the HS-SVD objective factors C in place without
    // crossing the host/execution boundary (one geometry's kernel is 7x7).
    // On device execution memory, HS-SVD opts out of KokkosMolecularPosterior
    // (DevicePosterior::canUseDevicePosterior) and factors C through
    // KokkosBackend::deviceCholesky, so audited H2D/D2H transfers occur.
    if (hostMemory()) {
        EXPECT_LT(audit.max_boundary_to_host, 7u * 7u * sizeof(double));
        EXPECT_LT(audit.max_boundary_to_execution, 7u * 7u * sizeof(double));
        EXPECT_EQ(audit.device_to_host.calls, 0u);
        EXPECT_EQ(audit.host_to_device.calls, 0u);
    } else {
        EXPECT_GT(audit.host_to_device.calls, 0u);
        EXPECT_GT(audit.device_to_host.calls, 0u);
    }
    gpr_neb_result_destroy(band);
    gpr_atoms_destroy(atoms);
}

TEST(KokkosResidentOperation, HssvdMinimizeDoesNotDownloadTheFactor)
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
    // On host execution memory the HS-SVD objective factors the host matrix in
    // place. On device memory HS-SVD opts out of KokkosMolecularPosterior and
    // factors C via KokkosBackend::deviceCholesky.
    if (hostMemory()) {
        EXPECT_LT(audit.max_boundary_to_host, 7u * 7u * sizeof(double));
        EXPECT_LT(audit.max_boundary_to_execution, 7u * 7u * sizeof(double));
        EXPECT_EQ(audit.device_to_host.calls, 0u);
        EXPECT_EQ(audit.host_to_device.calls, 0u);
    } else {
        EXPECT_GT(audit.host_to_device.calls, 0u);
        EXPECT_GT(audit.device_to_host.calls, 0u);
    }
}

// The stable basis is Eigen arithmetic on the host kernel matrix: the
// factorization, the solves on the retained basis and the rank update copy
// nothing through Kokkos, in either linalg mode.
TEST(KokkosResidentOperation, HssvdBasisMakesNoKokkosCopy)
{
    Eigen::MatrixXd kernel(8, 8);
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j)
            kernel(i, j) = std::exp(-0.25 * (i - j) * (i - j));
        kernel(i, i) += 0.05;
    }
    const auto expectNoCopy = [](const char* op) {
        const KokkosTransferAuditStats audit = kokkosTransferAuditStats();
        EXPECT_EQ(audit.boundary_to_execution.calls, 0u) << op;
        EXPECT_EQ(audit.boundary_to_host.calls, 0u) << op;
        EXPECT_EQ(audit.host_to_device.calls, 0u) << op;
        EXPECT_EQ(audit.device_to_host.calls, 0u) << op;
        EXPECT_EQ(audit.device_to_device.calls, 0u) << op;
        EXPECT_EQ(audit.host_to_host.calls, 0u) << op;
    };
    gpr::test_helpers::RestoreLinalgThreads restore;
    for (int workers: {1, 4}) {
        const char* selected = workers == 1 ? "one worker" : "four workers";
        ASSERT_EQ(gpr_set_linalg_threads(workers), GPR_SUCCESS);
        resetKokkosTransferAuditStats();
        gpr::StableBasisND basis;
        ASSERT_TRUE(basis.factorizeKernelLapackRrr(kernel, 1e-12, 0.0, 0.0));
        EXPECT_GT(basis.rank(), 0);
        expectNoCopy(selected);

        const Eigen::VectorXd targets = Eigen::VectorXd::LinSpaced(8, 0.1, 0.8);
        const Eigen::VectorXd alpha = basis.solveNoisy(targets, 0.05);
        EXPECT_EQ(alpha.size(), 8);
        EXPECT_TRUE(alpha.allFinite());
        EXPECT_TRUE(std::isfinite(basis.logDetNoisy(0.05)));
        const Eigen::VectorXd prior = kernel.diagonal().array() + 0.05;
        EXPECT_EQ(
            basis.noisyBorderedVarianceIntervals(kernel, prior, 0.05).size(),
            8u);
        expectNoCopy(selected);

        Eigen::MatrixXd cross = Eigen::MatrixXd::Constant(8, 2, 0.02);
        Eigen::MatrixXd added(2, 2);
        added << 1.2, 0.04, 0.04, 1.1;
        gpr::StableBasisND updated;
        ASSERT_TRUE(updated.factorizeKernelAppend(basis, cross, added, 1e-12));
        EXPECT_GT(updated.rank(), 0);
        expectNoCopy(selected);
    }
}

// The production Hessian-vector product is prepareMeanHessian, reached
// from gpr_model_predict_hessian_action. The audit window is that call
// alone, after the model has been trained with HS-SVD left on.
TEST(KokkosResidentOperation, HssvdHessianVectorRecordsItsTransfers)
{
    constexpr int n_obs = 4;
    constexpr int n_coords = 6;
    double positions[n_obs * n_coords];
    double energies[n_obs];
    double gradients[n_obs * n_coords];
    for (int i = 0; i < n_obs; ++i) {
        double* row = positions + i * n_coords;
        std::fill(row, row + n_coords, 0.0);
        row[3] = 1.0 + 0.15 * i;
        row[4] = 0.05 * i;
        ASSERT_EQ(gpr_potential_lj(row, 2, 1.0, 1.0, &energies[i],
                                   gradients + i * n_coords),
                  0);
    }
    auto* atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    auto config = gpr_model_config_defaults();
    config.max_iter = 40;
    auto* model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    ASSERT_EQ(gpr_model_init(model, &config, atoms), 0);
    ASSERT_EQ(
        gpr_model_train(model, positions, energies, gradients, n_obs, n_coords),
        0);

    const double query[n_coords] = {0.0, 0.0, 0.0, 1.2, 0.02, 0.0};
    const double direction[n_coords] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    constexpr double step = 1e-5;
    double plus[n_coords], minus[n_coords], g_plus[n_coords], g_minus[n_coords];
    double energy = 0.0;
    for (int i = 0; i < n_coords; ++i) {
        plus[i] = query[i] + step * direction[i];
        minus[i] = query[i] - step * direction[i];
    }
    ASSERT_EQ(gpr_model_predict(model, plus, &energy, g_plus, n_coords), 0);
    ASSERT_EQ(gpr_model_predict(model, minus, &energy, g_minus, n_coords), 0);

    double product[n_coords];
    resetKokkosTransferAuditStats();
    ASSERT_EQ(gpr_model_predict_hessian_action(model, query, direction, product,
                                               n_coords),
              0);
    const auto audit = kokkosTransferAuditStats();
    double residual = 0.0;
    for (int i = 0; i < n_coords; ++i) {
        const double reference = (g_plus[i] - g_minus[i]) / (2.0 * step);
        const double error = product[i] - reference;
        residual += error * error;
        EXPECT_TRUE(std::isfinite(product[i]));
    }
    EXPECT_LT(std::sqrt(residual), 1e-4);

    // The product contracts the basis Eigen already holds, so this call
    // adds no copy. A square download would be the training factor leaving
    // that basis.
    EXPECT_EQ(audit.boundary_to_execution.calls, 0u);
    EXPECT_EQ(audit.boundary_to_execution.bytes, 0u);
    EXPECT_EQ(audit.boundary_to_host.calls, 0u);
    EXPECT_EQ(audit.boundary_to_host.bytes, 0u);
    EXPECT_EQ(audit.max_boundary_to_execution, 0u);
    EXPECT_EQ(audit.max_boundary_to_host, 0u);
    if (hostMemory()) {
        EXPECT_EQ(audit.host_to_device.calls, 0u);
        EXPECT_EQ(audit.device_to_host.calls, 0u);
        EXPECT_EQ(audit.device_to_device.calls, 0u);
        EXPECT_EQ(audit.host_to_host.calls, 0u);
        EXPECT_EQ(audit.host_to_host.bytes, 0u);
        EXPECT_EQ(audit.mirror_create_calls, 0u);
        EXPECT_EQ(audit.mirror_create_bytes, 0u);
    }
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

namespace {
using gpr::linalg::detail::KokkosCopyContext;

std::atomic<std::size_t> kokkos_audited_copies{0};
std::atomic<std::size_t> kokkos_bypassed_copies{0};

void countKokkosCopy(Kokkos::Tools::SpaceHandle, const char*, const void*,
                     Kokkos::Tools::SpaceHandle, const char*, const void*,
                     std::uint64_t)
{
    switch (gpr::linalg::detail::kokkosCopyContext()) {
        case KokkosCopyContext::Audited:
            kokkos_audited_copies.fetch_add(1, std::memory_order_relaxed);
            break;
        case KokkosCopyContext::Unaudited:
            kokkos_bypassed_copies.fetch_add(1, std::memory_order_relaxed);
            break;
        case KokkosCopyContext::ThirdParty:
            break;
    }
}

// Kokkos reports every view-to-view deep_copy to its tools interface,
// including the ones it short-circuits, so a copy that bypasses
// audited_deep_copy shows up here even when it moves no bytes.
struct KokkosCopyCounter {
    KokkosCopyCounter()
    {
        kokkos_audited_copies.store(0);
        kokkos_bypassed_copies.store(0);
        Kokkos::Tools::Experimental::set_begin_deep_copy_callback(
            &countKokkosCopy);
    }
    ~KokkosCopyCounter()
    {
        Kokkos::Tools::Experimental::set_begin_deep_copy_callback(nullptr);
    }
    KokkosCopyCounter(const KokkosCopyCounter&) = delete;
    KokkosCopyCounter& operator=(const KokkosCopyCounter&) = delete;
};
}  // namespace

TEST(KokkosResidentOperation, CopyCounterCatchesABypass)
{
    gpr::linalg::detail::ensure_kokkos();
    Kokkos::View<double*, Kokkos::HostSpace> source("bypass source", 4);
    Kokkos::View<double*, Kokkos::HostSpace> destination("bypass destination",
                                                         4);
    KokkosCopyCounter counter;
    gpr::linalg::detail::audited_deep_copy(
        Kokkos::DefaultHostExecutionSpace{}, destination, source,
        gpr::linalg::detail::CopyRole::Internal);
    EXPECT_EQ(kokkos_audited_copies.load(), 1u);
    EXPECT_EQ(kokkos_bypassed_copies.load(), 0u);
    Kokkos::deep_copy(destination, source);
    EXPECT_EQ(kokkos_bypassed_copies.load(), 1u);
}

TEST(KokkosResidentOperation, EveryKokkosCopyIsAudited)
{
    gpr::linalg::detail::ensure_kokkos();
    KokkosCopyCounter counter;
    resetKokkosTransferAuditStats();

    Fit fit(configuration());
    ASSERT_TRUE(std::isfinite(fit.condition()));
    Eigen::VectorXd mean, variance;
    fit.model.predict(fit.data.rows, fit.data.channels, &mean, &variance);
    EXPECT_TRUE(fit.model.gradient().allFinite());
    fit.model.setTargets(fit.y.array() + 0.2);
    EXPECT_TRUE(std::isfinite(fit.condition()));
    EXPECT_TRUE(fit.model.factorHandle()
                    ->solve(EigenMatrix::Identity(14, 1))
                    .allFinite());

    const EigenMatrix lower =
        hostFactor(fit.data, fit.magnitude, fit.constant, fit.lengths(0),
                   fit.nugget, fit.noise, fit.jitter);
    gpr::linalg::KokkosWorkspace workspace;
    const EigenMatrix rhs = EigenMatrix::Identity(14, 2);
    EXPECT_TRUE(workspace.forward(lower, rhs).allFinite());
    EXPECT_TRUE(workspace.solve(lower, rhs).allFinite());
    EXPECT_TRUE(workspace.squaredNorms(lower, rhs).allFinite());
    EXPECT_TRUE(workspace.inverse(lower).allFinite());

    EXPECT_EQ(kokkos_bypassed_copies.load(), 0u);
    // Fills report no copy to Kokkos Tools, so the audit can only be larger.
    EXPECT_GT(kokkos_audited_copies.load(), 0u);
    const KokkosTransferAuditStats audit = kokkosTransferAuditStats();
    EXPECT_LE(kokkos_audited_copies.load(),
              audit.host_to_device.calls + audit.device_to_host.calls +
                  audit.device_to_device.calls + audit.host_to_host.calls);
}
