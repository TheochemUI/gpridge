// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The GP factor, the triangular solve, the hyperparameter-gradient
// contraction and the HS-SVD dual-kernel eigenpairs must be the same bits
// under every OpenBLAS kernel. The
// kernel is chosen when the library initializes, so each coretype is a
// fresh process.

#include <sys/wait.h>
#include <unistd.h>

#include <Eigen/Dense>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

#include "backend/Macros.h"
#include "gpr/linalg/Backend.h"
#include "gpr/linalg/LinalgThreads.h"
#include "gpr/linalg/TeamEigen.h"
#include "gpr/ml/gp/StableBasis.h"

namespace {

std::uint64_t mix(std::uint64_t h, const double* data, Eigen::Index count)
{
    for (Eigen::Index i = 0; i < count; ++i) {
        std::uint64_t bits = 0;
        std::memcpy(&bits, data + i, sizeof(bits));
        h = (h ^ bits) * 1099511628211ULL;
    }
    return h;
}

std::uint64_t digest()
{
    constexpr int n = 128;
    Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(n, n);
    for (int j = 0; j < n; ++j) {
        for (int i = j; i < n; ++i) {
            const double off = ((i * 17 + j * 3) % 19) * 0.01;
            covariance(i, j) = i == j ? 4.0 + 0.01 * j : off;
        }
    }
    Eigen::VectorXd rhs(n);
    for (int i = 0; i < n; ++i)
        rhs(i) = 0.02 * ((i * 5) % 13);
    Eigen::MatrixXd derivative = Eigen::MatrixXd::Zero(n, n);
    for (int j = 0; j < n; ++j)
        for (int i = j; i < n; ++i)
            derivative(i, j) = derivative(j, i) = ((i * 9 + j) % 7) * 0.003;

    gpr::linalg::configureLinalgThreads(1);
    Eigen::MatrixXd factor;
    if (!gpr::linalg::cholesky(covariance, factor)) return 0;
    const Eigen::VectorXd forward = gpr::linalg::forward_solve(factor, rhs);
    const Eigen::VectorXd solved = gpr::linalg::back_solve(factor, forward);
    const Eigen::MatrixXd inverse = gpr::linalg::cholesky_inverse(factor);

    // The NLML gradient term 1/2 (alpha alpha^T - K^{-1}) : dK.
    const double contraction =
        0.5 * ((solved * solved.transpose() - inverse).cwiseProduct(derivative))
                  .sum();

    // The HS-SVD dual kernel. GP-NEB follows these eigenvectors, so a
    // coretype that moves them moves the oracle count.
    const Eigen::MatrixXd kernel = covariance.selfadjointView<Eigen::Lower>();
    Eigen::VectorXd evals;
    Eigen::MatrixXd evecs;
    if (!gpr::linalg::covarianceEigenpairs(kernel, evals, evecs)) return 0;
    gpr::StableBasisND dual;
    if (!dual.factorizeKernelLapackRrr(kernel, /*sv_rtol=*/1.0e-13)) return 0;

    std::uint64_t h = 1469598103934665603ULL;
    h = mix(h, factor.data(), factor.size());
    h = mix(h, solved.data(), solved.size());
    h = mix(h, inverse.data(), inverse.size());
    h = mix(h, &contraction, 1);
    h = mix(h, evals.data(), evals.size());
    h = mix(h, evecs.data(), evecs.size());
    h = mix(h, dual.singularValues().data(), dual.singularValues().size());
    h = mix(h, dual.leftSingularVectors().data(),
            dual.leftSingularVectors().size());
    return h;
}

std::string childDigest(const char* coretype)
{
    int pipes[2];
    if (pipe(pipes) != 0) return {};
    const pid_t child = fork();
    if (child < 0) return {};
    if (child == 0) {
        dup2(pipes[1], STDOUT_FILENO);
        close(pipes[0]);
        close(pipes[1]);
        setenv("OPENBLAS_CORETYPE", coretype, 1);
        setenv("OMP_NUM_THREADS", "1", 1);
        setenv("OPENBLAS_NUM_THREADS", "1", 1);
        setenv("MKL_NUM_THREADS", "1", 1);
        execl("/proc/self/exe", "test_fixed_order_coretype", "--digest",
              static_cast<char*>(nullptr));
        _exit(127);
    }
    close(pipes[1]);
    std::string output;
    char buffer[256];
    ssize_t got = 0;
    while ((got = read(pipes[0], buffer, sizeof(buffer))) > 0)
        output.append(buffer, static_cast<std::size_t>(got));
    close(pipes[0]);
    int status = 0;
    waitpid(child, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) return {};
    while (!output.empty() && (output.back() == '\n' || output.back() == '\r'))
        output.pop_back();
    return output;
}

}  // namespace

void requirePublicationArgv()
{
    std::ifstream input("bench/uma/canonical_argv");
    if (!input) {
        std::cerr << "FAIL: bench/uma/canonical_argv\n";
        std::exit(1);
    }
    std::string text((std::istreambuf_iterator<char>(input)),
                     std::istreambuf_iterator<char>());
    const char* required[] = {
        "--nebmode\ngp_oie",
        "--nimages\n18",
        "--hyperparameter-mode\nrgmin:lbfgs",
        "--neb-band-engine\nrg-lbfgs",
        "--seed\n42",
        "--gp-hssvd\nfalse",
        "--linalg-threads\n1",
        "--kernel-threads\n1",
        "--gp-observation-archive\noff",
        "--max-wall-seconds\n600",
        "--converged-force\n0.0514221",
        "--gp-adaptive-prune-max\n128",
    };
    if (text.find("--linalg-mode") != std::string::npos) {
        std::cerr << "FAIL: canonical argv selects an arithmetic mode\n";
        std::exit(1);
    }
    for (const char* needle: required) {
        if (text.find(needle) == std::string::npos) {
            std::cerr << "FAIL: missing canonical band argument ("
                      << needle << ")\n";
            std::exit(1);
        }
    }
}

int main(int argc, char** argv)
{
    if (argc > 1 && std::strcmp(argv[1], "--digest") == 0) {
        std::cout << std::hex << digest() << "\n";
        return digest() == 0 ? 1 : 0;
    }
    requirePublicationArgv();
    const std::array<const char*, 3> cores = {"HASWELL", "SKYLAKEX",
                                              "COOPERLAKE"};
    std::string first;
    int failures = 0;
    for (const char* core: cores) {
        const std::string got = childDigest(core);
        std::cout << core << " " << got << "\n";
        if (got.empty()) {
            std::cerr << "FAIL: no digest for " << core << "\n";
            ++failures;
            continue;
        }
        if (first.empty())
            first = got;
        else if (got != first) {
            std::cerr << "FAIL: " << core << " differs from " << cores[0]
                      << "\n";
            ++failures;
        }
    }
    std::cout << (failures == 0 ? "fixed-order coretype: ok\n"
                                : "fixed-order coretype: FAILED\n");
    return failures == 0 ? 0 : 1;
}
