// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <cmath>
#include <stdexcept>
#include <vector>

// Centroid and per-atom spreads of a ring-polymer instanton, in the layout of
// the readcon "spreads" section: one RMS width per atom and Cartesian axis.
//
// - orbit: RMS of the bead positions about their centroid, the delocalization
//   carried by the imaginary-time orbit itself;
// - thermal: harmonic fluctuation width over the stable ring modes,
//   Cov(dq) = (1/beta_N) sum_k u_k u_k^T / lambda_k, averaged over beads; the
//   unstable mode, the phase mode and any excluded zero modes are omitted
//   because their widths are not Gaussian about this orbit;
// - model: orbit displacement induced by a Gaussian gradient error g,
//   Cov(dq) = H^+ Sigma_g H^+, averaged over beads.
// Inputs are mass-weighted; outputs are Cartesian, q = sqrt(m) x.
namespace gpr::quantum::ringspread {
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;

struct Spread {
    Matrix centroid;  // atoms x 3, Cartesian
    Matrix orbit;     // atoms x 3
    Matrix thermal;   // atoms x 3, empty unless requested
    Matrix model;     // atoms x 3, empty unless requested
    // sqrt(orbit^2 + thermal^2), the physical delocalization written as
    // spreads.
    Matrix physical() const
    {
        if (thermal.size() == 0) return orbit;
        return (orbit.array().square() + thermal.array().square())
            .sqrt()
            .matrix();
    }
};

inline void checkRing(const std::vector<Vector>& q, const Vector& roots)
{
    if (q.size() < 2 || roots.size() == 0 || roots.size() % 3 != 0 ||
        !(roots.array() > 0).all() || !roots.allFinite())
        throw std::invalid_argument(
            "Ring beads and positive mass roots for whole atoms required");
    for (const auto& x: q)
        if (x.size() != roots.size() || !x.allFinite())
            throw std::invalid_argument(
                "Finite beads matching the mass roots required");
}

// Per-atom RMS over beads of the diagonal of a bead-blocked covariance.
inline Matrix beadAveragedWidth(const Matrix& covariance, Eigen::Index N,
                                const Vector& roots)
{
    const Eigen::Index d = roots.size();
    Matrix width = Matrix::Zero(d / 3, 3);
    for (Eigen::Index j = 0; j < N; ++j)
        for (Eigen::Index k = 0; k < d; ++k) {
            const double variance = covariance(j * d + k, j * d + k);
            if (variance <
                -1e-12 * std::max(1., covariance.cwiseAbs().maxCoeff()))
                throw std::runtime_error("Negative bead variance");
            width(k / 3, k % 3) +=
                std::max(0., variance) / (roots(k) * roots(k));
        }
    return (width / static_cast<double>(N)).cwiseSqrt();
}

inline Spread orbitSpread(const std::vector<Vector>& q, const Vector& roots)
{
    checkRing(q, roots);
    const auto N = static_cast<double>(q.size());
    const Eigen::Index d = roots.size();
    Vector mean = Vector::Zero(d);
    for (const auto& x: q)
        mean += x;
    mean /= N;
    Vector second = Vector::Zero(d);
    for (const auto& x: q)
        second += (x - mean).array().square().matrix();
    Spread s;
    s.centroid.resize(d / 3, 3);
    s.orbit.resize(d / 3, 3);
    for (Eigen::Index k = 0; k < d; ++k) {
        s.centroid(k / 3, k % 3) = mean(k) / roots(k);
        s.orbit(k / 3, k % 3) = std::sqrt(second(k) / N) / roots(k);
    }
    return s;
}

// Stable-mode covariance of the ring about the orbit, without phase,
// unstable and excluded modes.
inline Matrix thermalCovariance(const std::vector<Vector>& q, const Matrix& H,
                                double betaN, const Matrix& excludedModes = {})
{
    const auto N = static_cast<Eigen::Index>(q.size());
    const Eigen::Index d = q.front().size();
    if (H.rows() != N * d || H.cols() != N * d || !H.allFinite() ||
        !(betaN > 0))
        throw std::invalid_argument(
            "A finite ring Hessian and positive beta_N required");
    Matrix Q = Matrix::Identity(N * d, N * d);
    if (excludedModes.size() != 0) {
        Eigen::HouseholderQR<Matrix> qr(excludedModes);
        const Matrix full = qr.householderQ();
        Q = full.rightCols(N * d - excludedModes.cols());
    }
    Eigen::SelfAdjointEigenSolver<Matrix> s(Q.transpose() *
                                            (.5 * (H + H.transpose())) * Q);
    if (s.info() != Eigen::Success)
        throw std::runtime_error("Ring spectrum failed");
    const Matrix U = Q * s.eigenvectors();
    Vector tangent(N * d);
    for (Eigen::Index j = 0; j < N; ++j)
        tangent.segment(j * d, d) = q[(j + 1) % N] - q[(j + N - 1) % N];
    Eigen::Index phase = -1;
    if (tangent.norm() > 0) {
        tangent.normalize();
        double best = .9;
        for (Eigen::Index k = 0; k < U.cols(); ++k)
            if (s.eigenvalues()(k) > 0 &&
                std::abs(U.col(k).dot(tangent)) > best)
                best = std::abs(U.col(k).dot(tangent)), phase = k;
    }
    const double scale = s.eigenvalues().cwiseAbs().maxCoeff();
    Matrix covariance = Matrix::Zero(N * d, N * d);
    for (Eigen::Index k = 0; k < U.cols(); ++k) {
        if (k == phase || !(s.eigenvalues()(k) > 0)) continue;
        if (!(s.eigenvalues()(k) > 1e-10 * scale))
            throw std::domain_error(
                "An unresolved zero mode must be supplied as an excluded mode");
        covariance.noalias() +=
            U.col(k) * U.col(k).transpose() / (betaN * s.eigenvalues()(k));
    }
    return covariance;
}

inline Spread instantonSpread(const std::vector<Vector>& q, const Vector& roots,
                              const Matrix& H, double betaN,
                              const Matrix& excludedModes = {})
{
    Spread s = orbitSpread(q, roots);
    s.thermal = beadAveragedWidth(thermalCovariance(q, H, betaN, excludedModes),
                                  static_cast<Eigen::Index>(q.size()), roots);
    return s;
}

// Adds the orbit displacement width induced by gradient covariance Sigma_g
// (bead-blocked, mass-weighted) through the phase-free pseudoinverse H^+.
inline void addModelSpread(Spread& s, const Matrix& pseudoInverse,
                           const Matrix& gradientCovariance,
                           const Vector& roots)
{
    const Eigen::Index n = pseudoInverse.rows();
    if (pseudoInverse.cols() != n || gradientCovariance.rows() != n ||
        gradientCovariance.cols() != n || n % roots.size() != 0)
        throw std::invalid_argument(
            "Matching pseudoinverse and gradient covariance required");
    s.model = beadAveragedWidth(
        pseudoInverse * gradientCovariance * pseudoInverse.transpose(),
        n / roots.size(), roots);
}
}  // namespace gpr::quantum::ringspread
