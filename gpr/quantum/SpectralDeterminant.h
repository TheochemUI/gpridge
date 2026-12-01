// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Dense>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>
#include <cmath>
#include <functional>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <vector>

// Determinants of large curvature operators without forming or diagonalising
// them, and the partition function of a soft mode that is not harmonic.
//
// softModePartition: a mode of curvature lambda that is periodic with mode
// volume a (a lattice translation, a soft rotation of a defect) is modelled by
// E(x) = A [1 - cos(2 pi x / a)], A = lambda a^2 / (4 pi^2). Its classical
// configurational integral over one period is
//
//   Z = a exp(-kappa lambda) I_0(kappa lambda),   kappa = a^2 / (4 pi^2 k_B T),
//
// which tends to the harmonic sqrt(2 pi k_B T / lambda) when kappa lambda is
// large and to the free a when it is small. A mode is harmonic when
// T < a^2 lambda / (2 pi k_B), roughly. This is the classical model; a stiff
// mode with hbar w >> k_B T is quantum and harmonic regardless.
//
// shiftedLogDetPlus: log det+ H, H with a few eigenvalues lambda_i at or near
// zero that must be excluded, from log det(H + alpha I) at several shifts.
// f(alpha) = log det(H + alpha I) - sum_i log(lambda_i + alpha) is analytic at
// alpha = 0 with f(0) = log det+ H and f'(0) = tr(H_+^-1), so a low-order
// polynomial through f on a grid of shifts extrapolates to it; the spread
// between fit orders is the extrapolation error.
//
// stochasticLogDet: log det A = tr log A for a symmetric positive A applied
// only through products A v, by stochastic Lanczos quadrature with Rademacher
// probes. Returns the estimate and its standard error over probes.
namespace gpr::quantum::spectraldet {
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
using Sparse = Eigen::SparseMatrix<double>;

// exp(-z) I_0(z) for z >= 0, finite for any z.
inline double scaledBesselI0(double z)
{
    if (!(z >= 0)) throw std::invalid_argument("Nonnegative argument required");
    // The library loses digits at large z; the series is converged below
    // rounding past 50.
    if (z < 50) return std::exp(-z) * std::cyl_bessel_i(0., z);
    // Asymptotic series: e^-z I_0(z) = (2 pi z)^-1/2 sum_k ((2k-1)!!)^2 / (k!
    // (8z)^k).
    double term = 1, sum = 1;
    // The series is asymptotic: stop at convergence or where the terms turn
    // upward.
    for (int k = 1; k < 200; ++k) {
        const double next = term * (2 * k - 1) * (2 * k - 1) / (8. * z * k);
        if (next >= term) break;
        term = next;
        sum += term;
        if (term < 1e-17 * sum) break;
    }
    return sum / std::sqrt(2 * std::numbers::pi * z);
}

struct SoftMode {
    double partition = 0;  // Z over one period
    double harmonic = 0;   // sqrt(2 pi kT / lambda)
    double ratio = 0;      // Z / harmonic
    bool harmonicRegime = false;
};

inline SoftMode softModePartition(double lambda, double volume, double kT)
{
    if (!(lambda >= 0) || !(volume > 0) || !(kT > 0))
        throw std::invalid_argument("lambda >= 0, a > 0 and kT > 0 required");
    const double z = volume * volume * lambda /
                     (4 * std::numbers::pi * std::numbers::pi * kT);
    SoftMode m;
    m.partition = volume * scaledBesselI0(z);
    m.harmonic = lambda > 0 ? std::sqrt(2 * std::numbers::pi * kT / lambda)
                            : std::numeric_limits<double>::infinity();
    m.ratio = lambda > 0 ? m.partition / m.harmonic : 0;
    m.harmonicRegime = kT < volume * volume * lambda / (2 * std::numbers::pi);
    return m;
}

struct Extrapolated {
    double value = 0, error = 0;
};

// excluded holds the eigenvalues to remove (from a partial diagonalisation).
inline Extrapolated shiftedLogDetPlus(const Sparse& H,
                                      const std::vector<double>& excluded,
                                      double alphaMin, double alphaMax,
                                      int shifts = 8)
{
    if (H.rows() != H.cols() || !(alphaMin > 0) || !(alphaMax > alphaMin) ||
        shifts < 4)
        throw std::invalid_argument(
            "Square H, 0 < alphaMin < alphaMax and at least four shifts "
            "required");
    Sparse identity(H.rows(), H.cols());
    identity.setIdentity();
    Vector alpha(shifts), f(shifts);
    for (int k = 0; k < shifts; ++k) {
        alpha(k) = alphaMin * std::pow(alphaMax / alphaMin,
                                       static_cast<double>(k) / (shifts - 1));
        Eigen::SimplicialLDLT<Sparse> ldlt(Sparse(H + alpha(k) * identity));
        if (ldlt.info() != Eigen::Success)
            throw std::runtime_error("Shifted factorisation failed");
        double logdet = 0;
        for (Eigen::Index i = 0; i < ldlt.vectorD().size(); ++i) {
            const double d = ldlt.vectorD()(i);
            if (!(d > 0))
                throw std::domain_error("The shift must make H positive");
            logdet += std::log(d);
        }
        for (double l: excluded) {
            if (!(l + alpha(k) > 0))
                throw std::domain_error(
                    "An excluded eigenvalue is below minus the shift");
            logdet -= std::log(l + alpha(k));
        }
        f(k) = logdet;
    }
    const auto fit = [&](int order) {
        Matrix V(shifts, order + 1);
        for (int k = 0; k < shifts; ++k)
            for (int p = 0; p <= order; ++p)
                V(k, p) = std::pow(alpha(k) / alphaMax, p);
        return V.colPivHouseholderQr().solve(f)(0);
    };
    const double one = fit(1), two = fit(2), three = fit(3);
    return {two, std::max(std::abs(two - one), std::abs(three - two))};
}

struct Stochastic {
    double value = 0, standardError = 0;
};

inline Stochastic stochasticLogDet(
    const std::function<Vector(const Vector&)>& apply, Eigen::Index n,
    int probes, int steps, unsigned seed = 1)
{
    if (n < 1 || probes < 2 || steps < 1)
        throw std::invalid_argument(
            "Size, at least two probes and steps required");
    std::mt19937_64 rng(seed);
    std::bernoulli_distribution coin(.5);
    std::vector<double> samples;
    for (int p = 0; p < probes; ++p) {
        Vector v(n);
        for (Eigen::Index i = 0; i < n; ++i)
            v(i) = coin(rng) ? 1. : -1.;
        const double norm2 = v.squaredNorm();
        const int m = static_cast<int>(std::min<Eigen::Index>(steps, n));
        Matrix Q(n, m);
        Vector a = Vector::Zero(m), b = Vector::Zero(m);
        Q.col(0) = v / std::sqrt(norm2);
        int used = m;
        for (int j = 0; j < m; ++j) {
            Vector w = apply(Q.col(j));
            a(j) = Q.col(j).dot(w);
            w -= a(j) * Q.col(j);
            if (j > 0) w -= b(j - 1) * Q.col(j - 1);
            for (int pass = 0; pass < 2; ++pass)
                w -= Q.leftCols(j + 1) * (Q.leftCols(j + 1).transpose() * w);
            if (j + 1 == m) break;
            b(j) = w.norm();
            if (!(b(j) > 1e-12 * std::abs(a(j)))) {
                used = j + 1;
                break;
            }
            Q.col(j + 1) = w / b(j);
        }
        Matrix T = Matrix::Zero(used, used);
        for (int j = 0; j < used; ++j) {
            T(j, j) = a(j);
            if (j + 1 < used) T(j, j + 1) = T(j + 1, j) = b(j);
        }
        Eigen::SelfAdjointEigenSolver<Matrix> s(T);
        if (s.info() != Eigen::Success || !(s.eigenvalues().minCoeff() > 0))
            throw std::domain_error(
                "Stochastic log-det needs a positive operator");
        double quad = 0;
        for (int j = 0; j < used; ++j)
            quad += s.eigenvectors()(0, j) * s.eigenvectors()(0, j) *
                    std::log(s.eigenvalues()(j));
        samples.push_back(norm2 * quad);
    }
    double mean = 0;
    for (double x: samples)
        mean += x;
    mean /= probes;
    double var = 0;
    for (double x: samples)
        var += (x - mean) * (x - mean);
    var /= (probes - 1);
    return {mean, std::sqrt(var / probes)};
}
}  // namespace gpr::quantum::spectraldet
