// SPDX-License-Identifier: MIT
#include <Eigen/LU>
#include <cmath>
#include <iostream>
#include <numbers>
#include <string>

#include "gpr/quantum/RingCentroidSpread.h"

using namespace gpr::quantum::ringspread;
namespace {
int checks = 0;
void check(bool value, const std::string& what)
{
    ++checks;
    if (!value) throw std::runtime_error("Ring centroid spread: " + what);
}
}  // namespace

int main()
{
    // One atom of mass 4 in mass-weighted coordinates: a cubic barrier along
    // x and harmonic y and z with frequency 2.
    const int N = 16;
    const double beta = 12, betaN = beta / N, spring = 1 / (betaN * betaN),
                 omega = 2, root = 2;
    std::vector<double> x(N);
    for (int j = 0; j < N; ++j)
        x[j] = .55 + .45 * std::cos(2 * std::numbers::pi * j / N);
    for (int iteration = 0; iteration < 200; ++iteration) {
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(N, N);
        Eigen::VectorXd g(N);
        for (int j = 0; j < N; ++j) {
            g(j) = spring * (2 * x[j] - x[(j + 1) % N] - x[(j + N - 1) % N]) +
                   x[j] - x[j] * x[j];
            H(j, j) = 2 * spring + 1 - 2 * x[j];
            H(j, (j + 1) % N) -= spring;
            H(j, (j + N - 1) % N) -= spring;
        }
        if (g.norm() < 1e-13) break;
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> s(H);
        Eigen::VectorXd step = Eigen::VectorXd::Zero(N);
        for (int k = 0; k < N; ++k)
            if (std::abs(s.eigenvalues()(k)) > 1e-3)
                step += s.eigenvectors().col(k) *
                        s.eigenvectors().col(k).dot(g) / s.eigenvalues()(k);
        for (int j = 0; j < N; ++j)
            x[j] -= step(j);
    }
    std::vector<Eigen::VectorXd> q;
    for (int j = 0; j < N; ++j)
        q.push_back((Eigen::VectorXd(3) << x[j], 0, 0).finished());
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3 * N, 3 * N);
    for (int j = 0; j < N; ++j) {
        const Eigen::Vector3d curvature(1 - 2 * x[j], omega * omega,
                                        omega * omega);
        for (int k = 0; k < 3; ++k) {
            H(3 * j + k, 3 * j + k) = 2 * spring + curvature(k);
            H(3 * j + k, 3 * ((j + 1) % N) + k) -= spring;
            H(3 * j + k, 3 * ((j + N - 1) % N) + k) -= spring;
        }
    }
    const Eigen::VectorXd roots = Eigen::VectorXd::Constant(3, root);
    const Spread s = instantonSpread(q, roots, H, betaN);

    double mean = 0, second = 0;
    for (double v: x)
        mean += v / N;
    for (double v: x)
        second += (v - mean) * (v - mean) / N;
    check(std::abs(s.centroid(0, 0) - mean / root) < 1e-14,
          "centroid in Cartesian units");
    check(std::abs(s.orbit(0, 0) - std::sqrt(second) / root) < 1e-14,
          "orbit spread along x");
    check(s.orbit(0, 1) == 0 && s.orbit(0, 2) == 0,
          "no orbit spread transverse to the orbit");

    double variance = 0;
    for (int k = 0; k < N; ++k) {
        const double sine = std::sin(std::numbers::pi * k / N);
        variance += 1 / (omega * omega + 4 * spring * sine * sine);
    }
    variance /= betaN * N;
    std::cout << "thermal y width " << s.thermal(0, 1) << " exact "
              << std::sqrt(variance) / root << "\n";
    check(std::abs(s.thermal(0, 1) - std::sqrt(variance) / root) < 1e-12,
          "discrete ring oscillator width");
    check(std::abs(s.thermal(0, 2) - s.thermal(0, 1)) < 1e-14,
          "isotropic transverse widths");
    check(s.thermal(0, 0) > 0, "stable longitudinal modes fluctuate");
    const Eigen::MatrixXd physical = s.physical();
    check(std::abs(physical(0, 0) -
                   std::hypot(s.orbit(0, 0), s.thermal(0, 0))) < 1e-15,
          "physical spread adds orbit and thermal variances");

    // A unit isotropic gradient error displaces the orbit by H^+ g.
    Spread m = s;
    const Eigen::MatrixXd Hinverse = H.inverse();
    addModelSpread(m, Hinverse, Eigen::MatrixXd::Identity(3 * N, 3 * N), roots);
    double expected = 0;
    const Eigen::MatrixXd covariance = Hinverse * Hinverse.transpose();
    for (int j = 0; j < N; ++j)
        expected += covariance(3 * j + 1, 3 * j + 1) / (root * root * N);
    check(std::abs(m.model(0, 1) - std::sqrt(expected)) < 1e-12,
          "model spread from gradient covariance");

    bool rejected = false;
    try {
        orbitSpread(q, Eigen::VectorXd::Constant(2, 1.));
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, "mass roots must cover whole atoms");
    std::cout << checks << " ring centroid spread checks passed\n";
}
