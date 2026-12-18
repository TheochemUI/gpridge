// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "gpr/linalg/SafeMath.h"
#include "gpr/quantum/HarmonicBathResponse.h"
#include "gpr/quantum/InstantonRatePosterior.h"

// Harmonic environment eliminated exactly from an N-bead ring. With the
// environment x coupled to the ring coordinates q through the Hessian blocks
// [[H_qq, C^T], [C, A]], the Gaussian integral over each ring normal mode of x
// leaves the imaginary-time kernel
//
//   U_env = (1/2) sum_k qhat_k^dagger Gamma_k qhat_k,
//   nu_k^2 = (2 / (beta_N hbar))^2 sin^2(pi k / N),
//
// with Gamma_k = -C^T (A + nu_k^2)^-1 C when V holds the environment frozen,
// and Gamma_k = C^T [A^-1 - (A + nu_k^2)^-1] C when V is the relaxed
// (adiabatic) potential. The relaxed kernel vanishes on the centroid, is
// positive, and tends to the full static relaxation as nu_k grows; its
// N -> infinity limit is the Caldeira-Leggett friction at the Matsubara
// frequencies. Both are exact at every bead count.
//
// The responses C^T (A + s)^-1 C come with Loewner bounds from
// bathresponse::boundResponse, built from native Hessian-vector products of
// the environment, so every Gamma_k is known to lie in [lower_k, upper_k].
// The first-order change of ln k under any kernel error d Gamma is
// tr(W dK) with W fixed by the converged ring, and its supremum over the
// Loewner box is a nuclear norm (logRateSensitivity).
namespace gpr::quantum::ringbath {
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;

enum class Potential { Frozen, Relaxed };

// nu_k^2 for k = 0..N/2; modes k and N - k share a frequency.
inline Vector matsubaraShifts(Eigen::Index beads, double betaN, double hbar = 1)
{
    if (beads < 2 || !(betaN > 0) || !(hbar > 0) || !std::isfinite(betaN) ||
        !std::isfinite(hbar))
        throw std::invalid_argument(
            "At least two beads and positive beta_N and hbar required");
    Vector shifts(beads / 2 + 1);
    for (Eigen::Index k = 0; k < shifts.size(); ++k) {
        const double s = 2 *
                         gpr::safemath::sinpi(static_cast<double>(k) /
                                              static_cast<double>(beads)) /
                         (betaN * hbar);
        shifts(k) = s * s;
    }
    return shifts;
}

struct Kernel {
    Potential potential = Potential::Relaxed;
    std::vector<Matrix> lower, upper;  // Gamma_k bounds for k = 0..N/2
    std::vector<Matrix> midpoint() const
    {
        std::vector<Matrix> mid;
        for (std::size_t k = 0; k < lower.size(); ++k)
            mid.push_back(.5 * (lower[k] + upper[k]));
        return mid;
    }
};

// C couples the ring coordinates of one bead to the environment, A >= alpha I
// is the environment Hessian, Q an orthonormal basis containing range(C), and
// AQ the native actions of A on Q. When Q spans the environment the bounds
// coincide with the exact kernel.
inline Kernel boundKernel(Potential potential, const Matrix& C, const Matrix& Q,
                          const Matrix& AQ, double alpha, const Vector& shifts)
{
    if (shifts.size() < 2 || !shifts.allFinite() || shifts(0) != 0 ||
        (shifts.array() < 0).any())
        throw std::invalid_argument(
            "Matsubara shifts from matsubaraShifts required");
    if (!(alpha > 0))
        throw std::invalid_argument(
            "A positive environment spectral bound is required at the centroid "
            "shift");
    Kernel kernel;
    kernel.potential = potential;
    const auto r = C.cols();
    const auto zero = bathresponse::boundResponse(C, Q, AQ, alpha, 0.);
    for (Eigen::Index k = 0; k < shifts.size(); ++k) {
        const auto shifted =
            k == 0 ? zero
                   : bathresponse::boundResponse(C, Q, AQ, alpha, shifts(k));
        if (potential == Potential::Frozen) {
            kernel.lower.push_back(-shifted.upper);
            kernel.upper.push_back(-shifted.lower);
        } else if (k == 0) {
            kernel.lower.push_back(Matrix::Zero(r, r));
            kernel.upper.push_back(Matrix::Zero(r, r));
        } else {
            kernel.lower.push_back(zero.lower - shifted.upper);
            kernel.upper.push_back(zero.upper - shifted.lower);
        }
    }
    return kernel;
}

// Weight of Gamma_k in the bead block (j, l): the real Fourier projector.
inline double modeWeight(Eigen::Index k, Eigen::Index separation,
                         Eigen::Index beads)
{
    const double c = gpr::safemath::cospi(
        2.0 * static_cast<double>(k * separation) / static_cast<double>(beads));
    return (k == 0 || 2 * k == beads ? 1. : 2.) * c / beads;
}

inline void requireBlocks(const std::vector<Matrix>& blocks, Eigen::Index beads)
{
    if (beads < 2 || blocks.size() != static_cast<std::size_t>(beads / 2 + 1))
        throw std::invalid_argument(
            "One kernel block per Matsubara frequency k = 0..N/2 required");
    for (const auto& b: blocks)
        if (b.rows() != blocks.front().rows() || b.cols() != b.rows() ||
            !b.allFinite() || b.rows() == 0)
            throw std::invalid_argument(
                "Finite square kernel blocks of one size required");
}

// Block-circulant ring matrix K with U_env = x^T K x / 2 for the stacked bead
// displacements x, bead-major as in ratepost::Ring.
inline Matrix ringMatrix(const std::vector<Matrix>& blocks, Eigen::Index beads)
{
    requireBlocks(blocks, beads);
    const Eigen::Index d = blocks.front().rows();
    Matrix K = Matrix::Zero(beads * d, beads * d);
    for (Eigen::Index j = 0; j < beads; ++j)
        for (Eigen::Index l = 0; l < beads; ++l)
            for (std::size_t k = 0; k < blocks.size(); ++k)
                K.block(j * d, l * d, d, d) +=
                    modeWeight(static_cast<Eigen::Index>(k),
                               (j - l + beads) % beads, beads) *
                    .5 * (blocks[k] + blocks[k].transpose());
    return K;
}

// Adjoint of ringMatrix: tr(W ringMatrix(blocks)) = sum_k tr(projected_k
// blocks_k).
inline std::vector<Matrix> projectRing(const Matrix& W, Eigen::Index beads,
                                       Eigen::Index d)
{
    if (beads < 2 || d < 1 || W.rows() != beads * d || W.cols() != beads * d ||
        !W.allFinite())
        throw std::invalid_argument("Ring matrix of matching size required");
    std::vector<Matrix> projected(beads / 2 + 1, Matrix::Zero(d, d));
    for (Eigen::Index j = 0; j < beads; ++j)
        for (Eigen::Index l = 0; l < beads; ++l)
            for (std::size_t k = 0; k < projected.size(); ++k)
                projected[k] += modeWeight(static_cast<Eigen::Index>(k),
                                           (j - l + beads) % beads, beads) *
                                W.block(l * d, j * d, d, d);
    for (auto& p: projected)
        p = (.5 * (p + p.transpose())).eval();
    return projected;
}

struct Sensitivity {
    Matrix ringWeight;                // W in d ln k = tr(W dK)
    std::vector<Matrix> modeWeights;  // projectRing(W)
    double halfWidth = 0;             // sup of |d ln k| over the kernel bounds
    double actionLower = 0, actionUpper = 0;  // U_env at the ring, certified
};

inline Matrix positiveRoot(const Matrix& D)
{
    Eigen::SelfAdjointEigenSolver<Matrix> s(.5 * (D + D.transpose()));
    if (s.info() != Eigen::Success)
        throw std::runtime_error("Kernel width spectrum failed");
    const double tolerance =
        1e-12 * std::max(1., s.eigenvalues().cwiseAbs().maxCoeff());
    if (s.eigenvalues().minCoeff() < -tolerance)
        throw std::domain_error("Kernel bounds are not ordered");
    return s.eigenvectors() *
           s.eigenvalues().cwiseMax(0.).cwiseSqrt().asDiagonal() *
           s.eigenvectors().transpose();
}

inline double nuclearNorm(const Matrix& M)
{
    Eigen::SelfAdjointEigenSolver<Matrix> s(.5 * (M + M.transpose()),
                                            Eigen::EigenvaluesOnly);
    if (s.info() != Eigen::Success)
        throw std::runtime_error("Nuclear norm spectrum failed");
    return s.eigenvalues().cwiseAbs().sum();
}

// The ring was converged with the midpoint kernel included in ring.hessian and
// ring.reactantHessian, and w = ratepost::logRateWeights of that ring. Bead
// displacements are measured from the reactant, which a frozen kernel needs as
// its reference; the relaxed kernel ignores the centroid. To first order in
// d Gamma_k = Gamma_k - midpoint_k,
//
//   d ln k = -beta_N x^T dK x / 2 + w_g^T dK x - tr(H^+ dK) / 2 + tr(H_R^-1 dK)
//   / 2,
//
// where w_g are the bead-gradient weights: dK x is the gradient of the kernel
// error at the beads, its orbit response enters through w_g, and the action
// has no orbit term at a stationary ring. Over -D_k/2 <= d Gamma_k <= D_k/2,
// D_k = upper_k - lower_k, the supremum of tr(W_k d Gamma_k) is
// ||D_k^1/2 W_k D_k^1/2||_* / 2.
inline Sensitivity logRateSensitivity(const ratepost::Ring& ring,
                                      const ratepost::Weights& w,
                                      const Kernel& kernel)
{
    const auto N = static_cast<Eigen::Index>(ring.beads.size());
    requireBlocks(kernel.lower, N);
    requireBlocks(kernel.upper, N);
    const Eigen::Index d = kernel.lower.front().rows();
    if (N < 4 || ring.beads.front().size() != d ||
        w.pseudoInverse.rows() != N * d)
        throw std::invalid_argument(
            "Kernel, ring and weights dimensions must match");
    const bool hasReactant = ring.reactantHessian.size() != 0;
    if (kernel.potential == Potential::Frozen && !hasReactant)
        throw std::invalid_argument(
            "A frozen environment kernel needs the reactant as reference");
    const Vector reference = hasReactant ? ring.reactant : Vector::Zero(d);
    Vector x(N * d), wg(N * d);
    const Eigen::Index sites = hasReactant ? N + 1 : N;
    if (w.channels.size() != sites * (d + 1))
        throw std::invalid_argument("Weights do not match the ring");
    for (Eigen::Index j = 0; j < N; ++j) {
        x.segment(j * d, d) = ring.beads[j] - reference;
        for (Eigen::Index c = 0; c < d; ++c)
            wg(j * d + c) = w.channels(ratepost::siteChannel(sites, j, c));
    }
    Sensitivity result;
    Matrix W = -.5 * ring.betaN * x * x.transpose() +
               .5 * (wg * x.transpose() + x * wg.transpose()) -
               .5 * w.pseudoInverse;
    if (hasReactant) {
        Eigen::LLT<Matrix> reactant(ring.reactantHessian);
        if (reactant.info() != Eigen::Success)
            throw std::domain_error("A positive reactant ring is required");
        W += .5 * reactant.solve(Matrix::Identity(N * d, N * d));
    }
    result.ringWeight = .5 * (W + W.transpose());
    result.modeWeights = projectRing(result.ringWeight, N, d);
    for (std::size_t k = 0; k < kernel.lower.size(); ++k) {
        const Matrix root = positiveRoot(kernel.upper[k] - kernel.lower[k]);
        result.halfWidth +=
            .5 * nuclearNorm(root * result.modeWeights[k] * root);
    }
    result.actionLower = .5 * x.dot(ringMatrix(kernel.lower, N) * x);
    result.actionUpper = .5 * x.dot(ringMatrix(kernel.upper, N) * x);
    return result;
}
}  // namespace gpr::quantum::ringbath
