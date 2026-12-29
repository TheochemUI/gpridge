// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gpr/linalg/Backend.h"

namespace {

using Clock = std::chrono::steady_clock;

struct Counters {
    std::size_t factor_uploads = 0;
    std::size_t factor_upload_bytes = 0;
    std::size_t rhs_upload_bytes = 0;
    std::size_t result_download_bytes = 0;
};

int parseInteger(const char* text, const char* name)
{
    std::size_t consumed = 0;
    const std::string value(text);
    const long long parsed = std::stoll(value, &consumed);
    if (consumed != value.size() || parsed < std::numeric_limits<int>::min() ||
        parsed > std::numeric_limits<int>::max())
        throw std::invalid_argument(std::string("invalid ") + name);
    return static_cast<int>(parsed);
}

gpr::EigenMatrix makeCovariance(int order)
{
    gpr::EigenMatrix covariance(order, order);
    for (int column = 0; column < order; ++column) {
        for (int row = 0; row < order; ++row) {
            const int distance = std::abs(row - column);
            const double toeplitz = std::exp(-0.075 * distance);
            const double rank_one = 0.05 * std::sin(0.031 * (row + 1)) *
                                    std::sin(0.031 * (column + 1));
            covariance(row, column) = toeplitz + rank_one;
        }
        covariance(column, column) += 1.5;
    }
    return covariance;
}

gpr::EigenMatrix makeRhs(int order, int columns)
{
    gpr::EigenMatrix rhs(order, columns);
    for (int column = 0; column < columns; ++column)
        for (int row = 0; row < order; ++row)
            rhs(row, column) =
                std::sin(0.17 * (row + 1) + 0.11 * (column + 1)) +
                0.25 * std::cos(0.07 * (row + 1) * (column + 1));
    return rhs;
}

gpr::EigenMatrix eigenSolve(const gpr::EigenMatrix& factor,
                            const gpr::EigenMatrix& rhs)
{
    gpr::EigenMatrix result = factor.triangularView<Eigen::Lower>().solve(rhs);
    result = factor.transpose().triangularView<Eigen::Upper>().solve(result);
    return result;
}

Eigen::VectorXd eigenSquaredNorms(const gpr::EigenMatrix& factor,
                                  const gpr::EigenMatrix& rhs)
{
    const gpr::EigenMatrix solved =
        factor.triangularView<Eigen::Lower>().solve(rhs);
    return solved.colwise().squaredNorm().transpose();
}

double relativeDifference(const gpr::EigenMatrix& actual,
                          const gpr::EigenMatrix& reference)
{
    return (actual - reference).norm() /
           std::max(reference.norm(), std::numeric_limits<double>::min());
}

double relativeDifference(const Eigen::VectorXd& actual,
                          const Eigen::VectorXd& reference)
{
    return (actual - reference).norm() /
           std::max(reference.norm(), std::numeric_limits<double>::min());
}

double solveError(const gpr::EigenMatrix& covariance,
                  const gpr::EigenMatrix& rhs, const gpr::EigenMatrix& actual,
                  const gpr::EigenMatrix& reference)
{
    const double agreement = relativeDifference(actual, reference);
    const double residual =
        (covariance * actual - rhs).norm() /
        std::max(rhs.norm(), std::numeric_limits<double>::min());
    return std::max(agreement, residual);
}

double factorError(const gpr::EigenMatrix& covariance,
                   const gpr::EigenMatrix& factor,
                   const gpr::EigenMatrix& reference)
{
    if (factor.rows() != covariance.rows() ||
        factor.cols() != covariance.cols() || !factor.allFinite())
        return std::numeric_limits<double>::infinity();

    long double difference_squared = 0.0;
    long double reference_squared = 0.0;
    for (Eigen::Index column = 0; column < factor.cols(); ++column) {
        for (Eigen::Index row = column; row < factor.rows(); ++row) {
            const long double difference =
                factor(row, column) - reference(row, column);
            difference_squared += difference * difference;
            const long double value = reference(row, column);
            reference_squared += value * value;
        }
    }

    double error = std::sqrt(static_cast<double>(
        difference_squared / std::max(reference_squared, 1.0L)));

    if (factor.rows() <= 256) {
        const gpr::EigenMatrix reconstructed = factor * factor.transpose();
        error =
            std::max(error, (reconstructed - covariance).norm() /
                                std::max(covariance.norm(),
                                         std::numeric_limits<double>::min()));
        return error;
    }

    const Eigen::Index last = factor.rows() - 1;
    const std::array<Eigen::Index, 5> samples{
        0, factor.rows() / 4, factor.rows() / 2, (3 * factor.rows()) / 4, last};

    for (const Eigen::Index row: samples) {
        for (const Eigen::Index column: samples) {
            long double reconstructed = 0.0;
            const Eigen::Index extent = std::min(row, column);
            for (Eigen::Index k = 0; k <= extent; ++k)
                reconstructed += static_cast<long double>(factor(row, k)) *
                                 factor(column, k);
            const double denominator =
                std::max(1.0, std::abs(covariance(row, column)));
            error =
                std::max(error, std::abs(static_cast<double>(reconstructed) -
                                         covariance(row, column)) /
                                    denominator);
        }
    }
    return error;
}

const char* selectedRouteName([[maybe_unused]] int order,
                              [[maybe_unused]] int columns = 0)
{
#if defined(GPR_LINALG_CUSOLVER)
    using Dispatch = gpr::linalg::DenseDeviceDispatch;
    const bool device = columns == 0 ? Dispatch::factor(order)
                                     : Dispatch::solve(order, columns);
    return device ? "cusolver_stateless" : "cusolver_host";
#elif defined(GPR_LINALG_CHOLMOD)
    return "cholmod_stateless";
#elif defined(GPR_LINALG_KOKKOS)
    return "kokkos_stateless";
#elif defined(GPR_LINALG_STDPAR)
    return "stdpar_stateless";
#elif defined(GPR_LINALG_SLATE)
    return "slate_stateless";
#elif defined(GPR_LINALG_SCALAPACK)
    return "scalapack_stateless";
#else
    return "eigen_selected_stateless";
#endif
}

void printRow(const char* route, const char* operation, int order, int rhs,
              int repeat, double seconds, double error,
              const Counters& counters = {})
{
    std::cout << route << ',' << operation << ',' << order << ',' << rhs << ','
              << repeat << ',' << std::setprecision(17) << seconds << ','
              << error << ',' << counters.factor_uploads << ','
              << counters.factor_upload_bytes << ','
              << counters.rhs_upload_bytes << ','
              << counters.result_download_bytes << '\n';
}

#ifdef GPR_LINALG_KOKKOS
Counters difference(const gpr::linalg::KokkosTransferStats& after,
                    const gpr::linalg::KokkosTransferStats& before)
{
    return {after.factor_uploads - before.factor_uploads,
            after.factor_upload_bytes - before.factor_upload_bytes,
            after.rhs_upload_bytes - before.rhs_upload_bytes,
            after.result_download_bytes - before.result_download_bytes};
}
#endif

void requireAccurate(double error, const char* operation)
{
    if (!std::isfinite(error) || error > 1e-9)
        throw std::runtime_error(std::string(operation) +
                                 " exceeded the numerical error limit");
}

}  // namespace

int main(int argc, char** argv)
{
    try {
        if (argc != 4)
            throw std::invalid_argument(
                "usage: bench_dense_backend order rhs_columns repeats");

        const int order = parseInteger(argv[1], "order");
        const int rhs_columns = parseInteger(argv[2], "rhs_columns");
        const int repeats = parseInteger(argv[3], "repeats");

        if (order < 2 || order > 4096 || rhs_columns < 1 || rhs_columns > 512 ||
            repeats < 1 || repeats > 100)
            throw std::invalid_argument(
                "order, rhs_columns, or repeats is outside its safe range");

        const std::size_t n = static_cast<std::size_t>(order);
        const std::size_t q = static_cast<std::size_t>(rhs_columns);
        const std::size_t estimated_bytes =
            sizeof(double) * (8U * n * n + 12U * n * q);
        constexpr std::size_t memory_limit = 1536ULL * 1024ULL * 1024ULL;
        if (estimated_bytes > memory_limit)
            throw std::invalid_argument(
                "requested dimensions exceed the benchmark memory limit");

        const gpr::EigenMatrix covariance = makeCovariance(order);
        const gpr::EigenMatrix rhs = makeRhs(order, rhs_columns);

        Eigen::LLT<gpr::EigenMatrix> reference_decomposition(covariance);
        if (reference_decomposition.info() != Eigen::Success)
            throw std::runtime_error("deterministic covariance is not SPD");
        const gpr::EigenMatrix reference_factor(
            reference_decomposition.matrixL());
        const gpr::EigenMatrix reference_solution =
            reference_decomposition.solve(rhs);
        const Eigen::VectorXd reference_variance =
            eigenSquaredNorms(reference_factor, rhs);

        std::cout
            << "route,operation,order,rhs,repeat,wall_seconds,relative_error,"
               "factor_uploads,factor_upload_bytes,rhs_upload_bytes,"
               "result_download_bytes\n";

        {
            Eigen::LLT<gpr::EigenMatrix> warmup(covariance);
            if (warmup.info() != Eigen::Success)
                throw std::runtime_error("Eigen factorization warmup failed");

            for (int repeat = 0; repeat < repeats; ++repeat) {
                const auto start = Clock::now();
                Eigen::LLT<gpr::EigenMatrix> decomposition(covariance);
                const double seconds =
                    std::chrono::duration<double>(Clock::now() - start).count();
                if (decomposition.info() != Eigen::Success)
                    throw std::runtime_error("Eigen factorization failed");
                const gpr::EigenMatrix factor(decomposition.matrixL());
                const double error =
                    factorError(covariance, factor, reference_factor);
                requireAccurate(error, "Eigen factorization");
                printRow("eigen_host", "factorization", order, rhs_columns,
                         repeat, seconds, error);
            }
        }

        {
            gpr::EigenMatrix warmup_factor;
            if (!gpr::linalg::cholesky(covariance, warmup_factor))
                throw std::runtime_error(
                    "selected-backend factorization warmup failed");

            for (int repeat = 0; repeat < repeats; ++repeat) {
                gpr::EigenMatrix factor;
                const auto start = Clock::now();
                const bool accepted = gpr::linalg::cholesky(covariance, factor);
                const double seconds =
                    std::chrono::duration<double>(Clock::now() - start).count();
                if (!accepted)
                    throw std::runtime_error(
                        "selected-backend factorization failed");
                const double error =
                    factorError(covariance, factor, reference_factor);
                requireAccurate(error, "selected-backend factorization");
                printRow(selectedRouteName(order), "factorization", order,
                         rhs_columns, repeat, seconds, error);
            }
        }

        {
            static_cast<void>(eigenSolve(reference_factor, rhs));
            for (int repeat = 0; repeat < repeats; ++repeat) {
                const auto start = Clock::now();
                const gpr::EigenMatrix result =
                    eigenSolve(reference_factor, rhs);
                const double seconds =
                    std::chrono::duration<double>(Clock::now() - start).count();
                const double error =
                    solveError(covariance, rhs, result, reference_solution);
                requireAccurate(error, "Eigen covariance solve");
                printRow("eigen_host", "covariance_solve", order, rhs_columns,
                         repeat, seconds, error);
            }
        }

        {
            static_cast<void>(eigenSquaredNorms(reference_factor, rhs));
            for (int repeat = 0; repeat < repeats; ++repeat) {
                const auto start = Clock::now();
                const Eigen::VectorXd result =
                    eigenSquaredNorms(reference_factor, rhs);
                const double seconds =
                    std::chrono::duration<double>(Clock::now() - start).count();
                const double error =
                    relativeDifference(result, reference_variance);
                requireAccurate(error, "Eigen variance diagonal");
                printRow("eigen_host", "variance_diagonal", order, rhs_columns,
                         repeat, seconds, error);
            }
        }

        {
            static_cast<void>(gpr::linalg::back_solve_mat(
                reference_factor,
                gpr::linalg::forward_solve_mat(reference_factor, rhs)));

            for (int repeat = 0; repeat < repeats; ++repeat) {
                const auto start = Clock::now();
                gpr::EigenMatrix result =
                    gpr::linalg::forward_solve_mat(reference_factor, rhs);
                result = gpr::linalg::back_solve_mat(reference_factor, result);
                const double seconds =
                    std::chrono::duration<double>(Clock::now() - start).count();
                const double error =
                    solveError(covariance, rhs, result, reference_solution);
                requireAccurate(error, "selected-backend covariance solve");
                printRow(selectedRouteName(order, rhs_columns),
                         "covariance_solve", order, rhs_columns, repeat,
                         seconds, error);
            }
        }

        {
            static_cast<void>(
                gpr::linalg::forward_solve_mat_colwise_squared_norm(
                    reference_factor, rhs));

            for (int repeat = 0; repeat < repeats; ++repeat) {
                const auto start = Clock::now();
                const Eigen::VectorXd result =
                    gpr::linalg::forward_solve_mat_colwise_squared_norm(
                        reference_factor, rhs);
                const double seconds =
                    std::chrono::duration<double>(Clock::now() - start).count();
                const double error =
                    relativeDifference(result, reference_variance);
                requireAccurate(error, "selected-backend variance diagonal");
                printRow(selectedRouteName(order, rhs_columns),
                         "variance_diagonal", order, rhs_columns, repeat,
                         seconds, error);
            }
        }

#ifdef GPR_LINALG_KOKKOS
        {
            const auto upload_start = Clock::now();
            gpr::linalg::KokkosFactor factor(reference_factor);
            const double upload_seconds =
                std::chrono::duration<double>(Clock::now() - upload_start)
                    .count();
            printRow("kokkos_immutable", "factor_upload", order, rhs_columns,
                     -1, upload_seconds, 0.0,
                     difference(factor.transferStats(), {}));
            static_cast<void>(factor.solve(rhs));
            static_cast<void>(factor.squaredNorms(rhs));
            factor.resetTransferStats();
            for (int repeat = 0; repeat < repeats; ++repeat) {
                const auto before = factor.transferStats();
                const auto start = Clock::now();
                const gpr::EigenMatrix result = factor.solve(rhs);
                const double seconds =
                    std::chrono::duration<double>(Clock::now() - start).count();
                const auto after = factor.transferStats();
                const double error =
                    solveError(covariance, rhs, result, reference_solution);
                requireAccurate(error, "immutable factor covariance solve");
                printRow("kokkos_immutable", "covariance_solve", order,
                         rhs_columns, repeat, seconds, error,
                         difference(after, before));
            }
            for (int repeat = 0; repeat < repeats; ++repeat) {
                const auto before = factor.transferStats();
                const auto start = Clock::now();
                const Eigen::VectorXd result = factor.squaredNorms(rhs);
                const double seconds =
                    std::chrono::duration<double>(Clock::now() - start).count();
                const auto after = factor.transferStats();
                const double error =
                    relativeDifference(result, reference_variance);
                requireAccurate(error, "immutable factor variance diagonal");
                printRow("kokkos_immutable", "variance_diagonal", order,
                         rhs_columns, repeat, seconds, error,
                         difference(after, before));
            }
        }
#endif

#ifdef GPR_LINALG_KOKKOS
        {
            gpr::linalg::KokkosWorkspace workspace;
            static_cast<void>(workspace.solve(reference_factor, rhs));
            workspace.clear();
            workspace.resetTransferStats();

            for (int repeat = 0; repeat < repeats; ++repeat) {
                const auto before = workspace.transferStats();
                const auto start = Clock::now();
                const gpr::EigenMatrix result =
                    workspace.solve(reference_factor, rhs);
                const double seconds =
                    std::chrono::duration<double>(Clock::now() - start).count();
                const auto after = workspace.transferStats();

                const double error =
                    solveError(covariance, rhs, result, reference_solution);
                requireAccurate(error, "workspace covariance solve");
                printRow("kokkos_workspace", "covariance_solve", order,
                         rhs_columns, repeat, seconds, error,
                         difference(after, before));
            }
        }

        {
            gpr::linalg::KokkosWorkspace workspace;
            static_cast<void>(workspace.squaredNorms(reference_factor, rhs));
            workspace.clear();
            workspace.resetTransferStats();

            for (int repeat = 0; repeat < repeats; ++repeat) {
                const auto before = workspace.transferStats();
                const auto start = Clock::now();
                const Eigen::VectorXd result =
                    workspace.squaredNorms(reference_factor, rhs);
                const double seconds =
                    std::chrono::duration<double>(Clock::now() - start).count();
                const auto after = workspace.transferStats();

                const double error =
                    relativeDifference(result, reference_variance);
                requireAccurate(error, "workspace variance diagonal");
                printRow("kokkos_workspace", "variance_diagonal", order,
                         rhs_columns, repeat, seconds, error,
                         difference(after, before));
            }
        }
#endif
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
    }
    return 0;
}
