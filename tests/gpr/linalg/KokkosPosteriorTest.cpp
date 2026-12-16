// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Kokkos_Core.hpp>
#include <cmath>
#include <type_traits>

#include "gpr/linalg/KokkosBackend.h"
#include "gpr/linalg/KokkosDensePosterior.h"
#include "gpr/linalg/KokkosDeviceOps.h"

// The backend traits come from the build's device list; Kokkos picks its
// default execution space by type. They must name the same space, and each
// host thread space must report threads rather than Serial.
TEST(KokkosBackendTraits, NameTheDefaultExecutionSpace)
{
    using Traits = gpr::linalg::BackendTraits<gpr::linalg::backend::KokkosTag>;
    using Default = Kokkos::DefaultExecutionSpace;
    auto expected = gpr::linalg::ExecutionKind::Serial;
    auto memory = gpr::linalg::MemoryKind::Host;
#ifdef KOKKOS_ENABLE_OPENMP
    if (std::is_same_v<Default, Kokkos::OpenMP>)
        expected = gpr::linalg::ExecutionKind::HostThreads;
#endif
#ifdef KOKKOS_ENABLE_THREADS
    if (std::is_same_v<Default, Kokkos::Threads>)
        expected = gpr::linalg::ExecutionKind::HostThreads;
#endif
#ifdef KOKKOS_ENABLE_HPX
    if (std::is_same_v<Default, Kokkos::Experimental::HPX>)
        expected = gpr::linalg::ExecutionKind::HostThreads;
#endif
#ifdef KOKKOS_ENABLE_CUDA
    if (std::is_same_v<Default, Kokkos::Cuda>) {
        expected = gpr::linalg::ExecutionKind::Cuda;
        memory = gpr::linalg::MemoryKind::CudaDevice;
    }
#endif
#ifdef KOKKOS_ENABLE_HIP
    if (std::is_same_v<Default, Kokkos::HIP>) {
        expected = gpr::linalg::ExecutionKind::Hip;
        memory = gpr::linalg::MemoryKind::HipDevice;
    }
#endif
    constexpr auto reported_execution = Traits::execution;
    constexpr auto reported_memory = Traits::memory;
    EXPECT_EQ(reported_execution, expected);
    EXPECT_EQ(reported_memory, memory);
}

namespace {
using Exec = gpr::linalg::detail::exec_space;
using Posterior = gpr::linalg::detail::KokkosDensePosterior<Exec>;
using Matrix = gpr::EigenMatrix;

Posterior makePosterior(
    gpr::linalg::detail::TransferCounters* counters = nullptr)
{
    gpr::linalg::detail::ensure_kokkos();
    return Posterior(
        Exec{},
        [](const Exec& exec, const Posterior::matrix_type& factor) {
            auto work = factor;
            return gpr::linalg::detail::kokkosFactorLower(exec, work);
        },
        [](const Exec& exec, const Posterior::matrix_type& factor,
           const Posterior::matrix_type& rhs, bool transpose) {
            auto work = rhs;
            gpr::linalg::detail::solve_lower(exec, factor, work, transpose);
        },
        counters);
}

Posterior::matrix_type upload(const Matrix& matrix)
{
    Posterior::matrix_type result("posterior test matrix", matrix.rows(),
                                  matrix.cols());
    auto host = Kokkos::create_mirror_view(result);
    for (Eigen::Index j = 0; j < matrix.cols(); ++j)
        for (Eigen::Index i = 0; i < matrix.rows(); ++i)
            host(i, j) = matrix(i, j);
    Kokkos::deep_copy(result, host);
    return result;
}
Posterior::vector_type upload(const Eigen::VectorXd& vector)
{
    Posterior::vector_type result("posterior test vector", vector.size());
    auto host = Kokkos::create_mirror_view(result);
    for (Eigen::Index i = 0; i < vector.size(); ++i)
        host(i) = vector(i);
    Kokkos::deep_copy(result, host);
    return result;
}
Matrix covariance()
{
    Matrix value(3, 3);
    value << 4.0, 1.0, .5, 1.0, 3.0, .25, .5, .25, 2.5;
    return value;
}

template <class View>
void checkVector(const View& actual, const Eigen::VectorXd& expected)
{
    ASSERT_EQ(actual.extent(0), static_cast<std::size_t>(expected.size()));
    const auto host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, actual);
    for (Eigen::Index i = 0; i < expected.size(); ++i)
        EXPECT_NEAR(host(i), expected(i),
                    1e-12 * std::max(1.0, std::abs(expected(i))));
}
template <class View>
void checkMatrix(const View& actual, const Matrix& expected)
{
    ASSERT_EQ(actual.extent(0), static_cast<std::size_t>(expected.rows()));
    ASSERT_EQ(actual.extent(1), static_cast<std::size_t>(expected.cols()));
    const auto host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, actual);
    for (Eigen::Index j = 0; j < expected.cols(); ++j)
        for (Eigen::Index i = 0; i < expected.rows(); ++i)
            EXPECT_NEAR(host(i, j), expected(i, j),
                        1e-12 * std::max(1.0, std::abs(expected(i, j))));
}
}  // namespace

TEST(KokkosDensePosterior, ConditionsAndPredictsWithoutBulkCopies)
{
    gpr::linalg::detail::TransferCounters transfers;
    auto model = makePosterior(&transfers);
    const Matrix K = covariance();
    const Eigen::VectorXd y = (Eigen::VectorXd(3) << 1., -2., .5).finished();
    const Eigen::VectorXd noise =
        (Eigen::VectorXd(3) << .02, .03, .04).finished();
    const Eigen::VectorXd constant =
        (Eigen::VectorXd(3) << .2, 0., .1).finished();
    Matrix C = K + constant * constant.transpose();
    C.diagonal() += noise;
    C.diagonal().array() += .001;
    Eigen::LLT<Matrix> reference(C);
    const Matrix lower = reference.matrixL();
    const Eigen::VectorXd alpha = reference.solve(y);
    const double expected = lower.diagonal().array().log().sum() +
                            .5 * y.dot(alpha) +
                            1.5 * std::log(2. * std::acos(-1.));
    const double nll = model.condition(upload(K), upload(y), upload(noise),
                                       upload(constant), .001);
    ASSERT_TRUE(model.valid());
    EXPECT_NEAR(nll, expected, 1e-12);
    checkMatrix(model.factor(), lower);
    checkVector(model.alpha(), alpha);
    checkVector(model.whitened_targets(),
                lower.triangularView<Eigen::Lower>().solve(y));
    for (int columns: {2, 4, 2}) {
        Matrix cross(3, columns);
        for (int j = 0; j < columns; ++j)
            for (int i = 0; i < 3; ++i)
                cross(i, j) = .05 * (1 + i + j);
        const Eigen::VectorXd prior = Eigen::VectorXd::Constant(columns, 2.0);
        model.predict(upload(cross), upload(prior));
        checkVector(model.mean(), cross.transpose() * alpha);
        const Matrix whitened =
            lower.triangularView<Eigen::Lower>().solve(cross);
        const Eigen::VectorXd variance =
            prior - whitened.colwise().squaredNorm().transpose();
        checkVector(model.variance(), variance);
    }
    const auto weight = model.objective_weight();
    const Matrix expected_weight =
        .5 *
        (reference.solve(Matrix::Identity(3, 3)) - alpha * alpha.transpose());
    checkMatrix(weight, expected_weight);
    EXPECT_EQ(model.objective_weight().data(), weight.data());
    EXPECT_EQ(transfers.bulk_device_to_host, 0U);
    EXPECT_EQ(transfers.bulk_host_to_device, 0U);
    EXPECT_GE(transfers.scalar_device_to_host_bytes, 20U);
}

TEST(KokkosDensePosterior, IndependentOwnersRejectAndResize)
{
    auto first = makePosterior();
    auto second = makePosterior();
    const Matrix K = covariance();
    const Eigen::VectorXd y = Eigen::VectorXd::Ones(3);
    ASSERT_TRUE(std::isfinite(first.condition(upload(K), upload(y), .02)));
    ASSERT_TRUE(std::isfinite(
        second.condition(upload(K), upload((2. * y).eval()), .02)));
    Eigen::LLT<Matrix> reference(K + .02 * Matrix::Identity(3, 3));
    checkVector(first.alpha(), reference.solve(y));
    checkVector(second.alpha(), reference.solve(2. * y));
    Matrix rejected(2, 2);
    rejected << 1., 2., 2., 1.;
    const Eigen::VectorXd y2 = Eigen::VectorXd::Ones(2);
    EXPECT_TRUE(std::isinf(first.condition(upload(rejected), upload(y2), 0.)));
    EXPECT_FALSE(first.valid());
    EXPECT_EQ(first.factor().extent(0), 0U);
    checkVector(second.alpha(), reference.solve(2. * y));
    const Matrix accepted = Matrix::Identity(2, 2);
    ASSERT_TRUE(
        std::isfinite(first.condition(upload(accepted), upload(y2), .1)));
    checkVector(first.alpha(), y2 / 1.1);
}

TEST(KokkosDensePosterior, EquilibratesPhysicalRowsAcrossExtremeScales)
{
    auto model = makePosterior();
    Matrix K(2, 2);
    K << 1e-300, .1, .1, 1e300;
    const Eigen::VectorXd y = (Eigen::VectorXd(2) << 1e-150, 1e150).finished();
    Eigen::LLT<Matrix> reference(K);
    ASSERT_EQ(reference.info(), Eigen::Success);
    ASSERT_TRUE(std::isfinite(model.condition(upload(K), upload(y), 0.)));
    checkMatrix(model.factor(), Matrix(reference.matrixL()));
    checkVector(model.alpha(), reference.solve(y));
}

namespace {
// A device copy with contiguous storage, which a host mirror can take.
Posterior::matrix_type contiguous(const Posterior::matrix_type& view)
{
    Posterior::matrix_type result("posterior test contiguous", view.extent(0),
                                  view.extent(1));
    Kokkos::deep_copy(result, view);
    return result;
}
}  // namespace

TEST(KokkosDensePosterior, BordersTheFactorInsideReservedStorage)
{
    auto model = makePosterior();
    const Eigen::Index total = 9;
    Matrix basis = Matrix::Zero(total, total);
    for (Eigen::Index j = 0; j < total; ++j)
        for (Eigen::Index i = 0; i < total; ++i)
            basis(i, j) = std::sin(1.0 + 0.7 * i + 1.3 * j * j);
    const Matrix K = basis * basis.transpose() / total +
                     0.5 * Matrix::Identity(total, total);
    Eigen::VectorXd y(total), noise(total);
    for (Eigen::Index i = 0; i < total; ++i) {
        y(i) = std::cos(0.4 * i) - 0.1 * i;
        noise(i) = 0.01 * (1 + i % 3);
    }
    const auto covariance = [&](Eigen::Index n) {
        Matrix C = K.topLeftCorner(n, n);
        C.diagonal() += noise.head(n);
        return C;
    };

    const auto block = model.reserve(4, 6);
    ASSERT_EQ(model.capacity(), 6U);
    ASSERT_EQ(block.extent(0), 4U);
    EXPECT_EQ(block.stride(1), 6U);
    Kokkos::deep_copy(block, upload(Matrix(K.topLeftCorner(4, 4))));
    ASSERT_TRUE(
        std::isfinite(model.condition(block, upload(Eigen::VectorXd(y.head(4))),
                                      upload(Eigen::VectorXd(noise.head(4))))));
    const auto storage = model.factor().data();
    EXPECT_EQ(storage, block.data());
    const Matrix first = Eigen::LLT<Matrix>(covariance(4)).matrixL();
    checkMatrix(contiguous(model.factor()), first);
    const auto old_handle = model.factor();

    const auto append = [&](Eigen::Index old, Eigen::Index extra) {
        Matrix diagonal =
            covariance(old + extra).bottomRightCorner(extra, extra);
        const Matrix cross = K.block(0, old, old, extra);
        return model.append(upload(cross), upload(diagonal),
                            upload(Eigen::VectorXd(y.head(old + extra))));
    };
    const auto expectPosterior = [&](Eigen::Index n) {
        const Eigen::LLT<Matrix> reference(covariance(n));
        checkMatrix(contiguous(model.factor()), Matrix(reference.matrixL()));
        checkVector(model.alpha(), reference.solve(y.head(n)));
    };

    // Inside the capacity the border is written in place and the factor a
    // handle took before it is unchanged.
    ASSERT_TRUE(std::isfinite(append(4, 2)));
    EXPECT_EQ(model.capacity(), 6U);
    EXPECT_EQ(model.factor().data(), storage);
    expectPosterior(6);
    checkMatrix(contiguous(old_handle), first);

    // Beyond it the storage grows and keeps the factor.
    ASSERT_TRUE(std::isfinite(append(6, 3)));
    EXPECT_EQ(model.capacity(), Posterior::capacity_for(9));
    EXPECT_NE(model.factor().data(), storage);
    expectPosterior(9);
}
