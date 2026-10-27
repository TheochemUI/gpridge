// SPDX-License-Identifier: MIT
#include <Eigen/QR>
#include <chrono>
#include <iostream>
#include <string>

#include "gpr/quantum/ReflectedPotentialPath.h"
#include "gpr/quantum/SearchKktFactor.h"

using namespace gpr::quantum;
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
namespace {
void check(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}
M bordered(std::size_t nodes, Eigen::Index dimension, Eigen::Index gauges)
{
    const Eigen::Index nd = nodes * dimension;
    M matrix = M::Zero(nd + gauges, nd + gauges);
    for (std::size_t j = 0; j < nodes; ++j) {
        for (Eigen::Index a = 0; a < dimension; ++a) {
            matrix(j * dimension + a, j * dimension + a) =
                (a % 3 == 0 ? -.7 : 1.4) + .01 * std::sin(double(j + a)) +
                2. * double((j > 0) + (j + 1 < nodes));
            for (Eigen::Index b = 0; b < a; ++b)
                matrix(j * dimension + a, j * dimension + b) =
                    matrix(j * dimension + b, j * dimension + a) =
                        .005 / (1. + double(a - b));
            if (j)
                matrix(j * dimension + a, (j - 1) * dimension + a) =
                    matrix((j - 1) * dimension + a, j * dimension + a) = -2.;
        }
    }
    if (gauges) {
        M generators(nd, gauges);
        for (Eigen::Index i = 0; i < nd; ++i)
            for (Eigen::Index a = 0; a < gauges; ++a)
                generators(i, a) =
                    std::sin(.37 * double((i + 1) * (a + 1))) +
                    .2 * std::cos(.11 * double((i + 2) * (a + 2)));
        const Eigen::HouseholderQR<M> qr(generators);
        const M c = qr.householderQ() * M::Identity(nd, gauges);
        check((c.transpose() * c - M::Identity(gauges, gauges)).norm() < 1e-12,
              "The bordered fixture requires an orthonormal gauge");
        matrix.topRightCorner(nd, gauges) = c;
        matrix.bottomLeftCorner(gauges, nd) = c.transpose();
    }
    return matrix;
}
V known(Eigen::Index size, double offset = 0.)
{
    V result(size);
    for (Eigen::Index j = 0; j < size; ++j)
        result[j] = std::sin(.17 * double(j + 1) + offset);
    return result;
}
void compare(const M& matrix)
{
    const V exact = known(matrix.rows()), rhs = matrix * exact;
    SearchKktFactor<> dense, sparse(true, 1e-11);
    dense.compute(matrix);
    sparse.compute(matrix);
    check(sparse.usingSparse(), "The regular comparison must use sparse LU");
    const V a = dense.solve(rhs), b = sparse.solve(rhs);
    check(sparse.residualChecks() == 1 && sparse.residualCheckSeconds() >= 0.,
          "Every sparse solution must account for its original-matrix residual "
          "check");
    check((M(sparse.sparseMatrix()).array() == matrix.array()).all(),
          "Sparse conversion must retain every original coefficient exactly");
    check((a - b).norm() <= 1e-9 * std::max(1., a.norm()),
          "Sparse and dense indefinite search solutions differ");
    check((matrix * b - rhs).norm() <= 1e-11 * std::max(1., rhs.norm()),
          "The sparse solution must satisfy the original bordered equations");
    check((b - exact).norm() <= 1e-9 * std::max(1., exact.norm()),
          "The known constrained solution must be recovered");
}
struct FailedSparseFactor {
    void compute(const SearchSparseMatrix&) { }
    Eigen::ComputationInfo info() const
    {
        return Eigen::NumericalIssue;
    }
    V solve(const V&) const
    {
        throw std::logic_error("A failed sparse factor cannot be used");
    }
};
struct InvalidSparseSolve {
    void compute(const SearchSparseMatrix&) { }
    Eigen::ComputationInfo info() const
    {
        return Eigen::Success;
    }
    V solve(const V& rhs) const
    {
        return V::Zero(rhs.size());
    }
};
void benchmark(std::size_t nodes)
{
    const M matrix = bordered(nodes, 18, 6);
    SearchKktFactor<> dense, sparse(true, 1e-9);
    const auto a = std::chrono::steady_clock::now();
    dense.compute(matrix);
    const auto b = std::chrono::steady_clock::now();
    sparse.compute(matrix);
    const auto c = std::chrono::steady_clock::now();
    double denseSolve = 0, sparseSolve = 0, maximumDifference = 0,
           maximumResidual = 0;
    for (int trial = 0; trial < 12; ++trial) {
        const V rhs = matrix * known(matrix.rows(), .1 * trial);
        const auto d = std::chrono::steady_clock::now();
        const V x = dense.solve(rhs);
        const auto e = std::chrono::steady_clock::now();
        const V y = sparse.solve(rhs);
        const auto f = std::chrono::steady_clock::now();
        denseSolve += std::chrono::duration<double>(e - d).count();
        sparseSolve += std::chrono::duration<double>(f - e).count();
        maximumDifference = std::max(maximumDifference,
                                     (x - y).norm() / std::max(1., x.norm()));
        maximumResidual =
            std::max(maximumResidual,
                     (matrix * y - rhs).norm() / std::max(1., rhs.norm()));
    }
    check(sparse.usingSparse() && maximumDifference < 1e-8 &&
              maximumResidual < 1e-9,
          "The timed sparse solve must retain the dense solution and original "
          "residual");
    std::cout << "{\"benchmark_nodes\":" << nodes
              << ",\"coordinates_per_node\":18,\"gauge_columns\":6"
              << ",\"matrix_rows\":" << matrix.rows()
              << ",\"matrix_nonzeros\":" << sparse.sparseMatrix().nonZeros()
              << ",\"dense_factor_seconds\":"
              << std::chrono::duration<double>(b - a).count()
              << ",\"sparse_factor_seconds\":"
              << std::chrono::duration<double>(c - b).count()
              << ",\"dense_12_solve_seconds\":" << denseSolve
              << ",\"sparse_12_solve_seconds\":" << sparseSolve
              << ",\"sparse_residual_checks\":" << sparse.residualChecks()
              << ",\"sparse_residual_check_seconds\":"
              << sparse.residualCheckSeconds()
              << ",\"maximum_relative_solution_difference\":"
              << maximumDifference
              << ",\"maximum_relative_equation_residual\":" << maximumResidual
              << "}\n";
}
}  // namespace

int main(int argc, char** argv)
{
    try {
        M pivot(2, 2);
        pivot << 0, 1, 1, 0;
        compare(pivot);
        M near = M::Zero(4, 4);
        near.diagonal() << -2, 1e-14, 3, 5;
        near(0, 3) = near(3, 0) = .12;
        compare(near);
        M matrix = bordered(5, 3, 3);
        matrix(0, 13) = matrix(13, 0) = 1e-18;
        compare(matrix);
        const Eigen::Index size = matrix.rows();
        M permuted(size, size);
        for (Eigen::Index row = 0; row < size; ++row)
            for (Eigen::Index column = 0; column < size; ++column)
                permuted(row, column) =
                    matrix((7 * row) % size, (7 * column) % size);
        compare(permuted);
        M nonsymmetric = permuted;
        nonsymmetric(1, 7) += .003;
        compare(nonsymmetric);

        const V exact = known(matrix.rows()), rhs = matrix * exact;
        SearchKktFactor<FailedSparseFactor> failed(true);
        failed.compute(matrix);
        check(!failed.usingSparse() && failed.denseFallbacks() == 1 &&
                  (failed.solve(rhs) - exact).norm() < 1e-10,
              "A sparse factorization failure must recover with the original "
              "dense equations");
        SearchKktFactor<InvalidSparseSolve> invalid(true);
        invalid.compute(matrix);
        check((invalid.solve(rhs) - exact).norm() < 1e-10 &&
                  invalid.denseFallbacks() == 1 && !invalid.usingSparse(),
              "A failed sparse equation check must recover through dense LU");

        SearchKktFactor<> singular(true);
        singular.compute(M::Ones(2, 2));
        bool rejected = false;
        try {
            (void)singular.solve((V(2) << 1, 0).finished());
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected && singular.denseFallbacks() == 1,
              "A singular incompatible system must remain a failure after "
              "dense fallback");

        ReflectedSearchCache cache;
        cache.useSparseSolver(true);
        cache.build(matrix);
        check(cache.usingSparseSolver() &&
                  (cache.solve(rhs) - exact).norm() < 1e-10,
              "The retained cache must use the explicitly selected sparse "
              "factor");
        const V legacy = cache.factor().solve(rhs);
        check((legacy - exact).norm() < 1e-10 && cache.usingSparseSolver(),
              "Explicit dense-factor access must preserve the existing factor "
              "API");
        cache.useSparseSolver(false);
        check(cache.needsRefresh(),
              "Changing the selected solver must invalidate its cached matrix");
        cache.build(matrix);
        check(!cache.usingSparseSolver() &&
                  (cache.solve(rhs) - exact).norm() < 1e-10,
              "The default dense backend must retain its original solution");

        std::cout << "validated_sparse_cases=5 dense_fallback_cases=3 "
                     "cache_backend_checks=3\n";
        if (argc == 2) {
            const std::string prefix = "--benchmark-nodes=";
            const std::string value = argv[1];
            check(value.rfind(prefix, 0) == 0,
                  "Expected --benchmark-nodes=<stored-half-ring-nodes>");
            const auto nodes = std::stoull(value.substr(prefix.size()));
            check(nodes >= 2, "At least two stored nodes are required");
            benchmark(nodes);
        } else
            check(argc == 1, "At most one benchmark argument is supported");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
