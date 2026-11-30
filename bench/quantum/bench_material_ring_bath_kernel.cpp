// SPDX-License-Identifier: MIT
// Krylov-bounded ring environment kernel on a measured material bath.
//
// Input: a text file with the bath dimension n, then n lines "lambda_i c_i"
// giving the environment Hessian eigenvalues and the coupling of the
// reaction coordinate, in one consistent mass-weighted unit system.
// Arguments: bath file, temperature in K, hbar in the internal units, and
// the Boltzmann constant in the internal energy unit.
//
// The bench builds Lanczos bases of the environment from the coupling, one
// Hessian-vector product per vector, bounds the relaxed and frozen kernels
// Gamma_k at every ring frequency with ringbath::boundKernel, and reports
// the relative widths against the exact kernel of the full basis.
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string>

#include "gpr/quantum/RingBathKernel.h"

using namespace gpr::quantum;
using ringbath::Matrix;
using ringbath::Vector;

namespace {
Matrix lanczos(const Vector& eigenvalues, const Vector& start, Eigen::Index m)
{
    const Eigen::Index n = start.size();
    Matrix Q = Matrix::Zero(n, m);
    Q.col(0) = start / start.norm();
    for (Eigen::Index j = 1; j < m; ++j) {
        Vector w = eigenvalues.cwiseProduct(Q.col(j - 1));
        for (int pass = 0; pass < 2; ++pass)
            w -= Q.leftCols(j) * (Q.leftCols(j).transpose() * w);
        const double norm = w.norm();
        if (!(norm > 1e-13 * eigenvalues.cwiseAbs().maxCoeff()))
            return Q.leftCols(j);
        Q.col(j) = w / norm;
    }
    return Q;
}

struct Widths {
    double maximum = 0, k1 = 0, total = 0;
};

Widths widths(const ringbath::Kernel& bounded, const ringbath::Kernel& exact)
{
    Widths w;
    double width = 0, value = 0;
    for (std::size_t k = 1; k < exact.lower.size(); ++k) {
        const double d = bounded.upper[k](0, 0) - bounded.lower[k](0, 0);
        const double g = std::abs(exact.lower[k](0, 0));
        w.maximum = std::max(w.maximum, d / g);
        if (k == 1) w.k1 = d / g;
        width += d;
        value += g;
    }
    w.total = width / value;
    return w;
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc != 5) {
        std::cerr << "usage: bench_material_ring_bath_kernel bath.txt "
                     "temperature_K hbar kB\n";
        return 2;
    }
    std::ifstream in(argv[1]);
    Eigen::Index n = 0;
    in >> n;
    Vector lambda(n), c(n);
    for (Eigen::Index i = 0; i < n; ++i)
        in >> lambda(i) >> c(i);
    if (!in || n < 2) throw std::runtime_error("Could not read the bath file");
    const double temperature = std::stod(argv[2]), hbar = std::stod(argv[3]),
                 kB = std::stod(argv[4]);
    const double beta = 1 / (kB * temperature);
    const Matrix A = lambda.asDiagonal(), C = c;
    // A certified bound must lie strictly below the spectrum: a Ritz value
    // converging onto alpha leaves no room for the residual block.
    const double alpha = .99 * lambda.minCoeff();
    std::cout << std::unitbuf << std::setprecision(6);
    std::cout << "bath dimension " << n << ", lambda in [" << lambda.minCoeff()
              << ", " << lambda.maxCoeff()
              << "], static relaxation c^T A^-1 c = "
              << c.dot(lambda.cwiseInverse().cwiseProduct(c)) << "\n";

    // Continuum Matsubara frequencies, for comparison with exported samples.
    std::cout << "continuum relaxed kernel:";
    for (int k: {1, 2, 4, 8, 16, 32, 64, 128}) {
        const double nu = 2 * std::numbers::pi * k / (beta * hbar);
        const double g = (c.array().square() * nu * nu /
                          (lambda.array() * (lambda.array() + nu * nu)))
                             .sum();
        std::cout << " k=" << k << ":" << g;
    }
    std::cout << "\n";

    const Matrix full = Matrix::Identity(n, n);
    for (Eigen::Index N: {32, 128, 512, 2048}) {
        const Vector shifts = ringbath::matsubaraShifts(N, beta / N, hbar);
        for (auto potential:
             {ringbath::Potential::Relaxed, ringbath::Potential::Frozen}) {
            const auto exact =
                ringbath::boundKernel(potential, C, full, A, alpha, shifts);
            std::cout << "N=" << N
                      << (potential == ringbath::Potential::Relaxed ? " relaxed"
                                                                    : " frozen")
                      << " Gamma_1=" << exact.lower[1](0, 0)
                      << " Gamma_N/2=" << exact.lower.back()(0, 0) << "\n";
            std::cout << "  m  products  alpha  max_rel_width  k1_rel_width  "
                         "total_rel_width\n";
            for (Eigen::Index m: {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48}) {
                const Matrix Q = lanczos(lambda, c, m);
                for (double a: {alpha, .5 * alpha / .99}) {
                    const auto bounded = ringbath::boundKernel(
                        potential, C, Q, A * Q, a, shifts);
                    const Widths w = widths(bounded, exact);
                    std::cout << "  " << std::setw(2) << Q.cols() << "  "
                              << std::setw(8) << Q.cols() << "  "
                              << (a == alpha ? "0.99 " : "0.5  ") << "  "
                              << std::setw(12) << w.maximum << "  "
                              << std::setw(12) << w.k1 << "  " << std::setw(12)
                              << w.total << "\n";
                }
            }
        }
    }
}
