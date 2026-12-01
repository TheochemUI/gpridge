// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

// First-order response of a ring-polymer instanton log rate to an error in
// the potential. For a stationary ring of U(q) = springs + sum_j V(q_j),
// replacing V by V + v gives, by the envelope theorem and implicit
// differentiation of the stationarity condition H dq = -g,
//
//   d ln k = d ln L_Q - tr'(H^+ dH)/2 + tr(H_R^-1 dH_R)/2
//            - beta_N (sum_j v(q_j) - N v(r)),
//
// where tr' and H^+ exclude the ring phase mode, L_Q is the closed-orbit
// length and r the reactant minimum. Every term except the explicit
// curvature error grad^2 v is linear in the energies and gradients of v at
// the beads and the reactant, so its posterior variance is w^T Sigma w with
// Sigma the joint Gaussian-process covariance of those channels.
namespace gpr::quantum::ratepost {
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;

struct Ring {
    std::vector<Vector> beads;  // mass-weighted bead coordinates
    Matrix hessian;             // Hessian of U over all bead coordinates
    Vector reactant;            // mass-weighted reactant minimum
    Matrix reactantHessian;     // Hessian of U for the collapsed reactant ring
    Matrix reactantCurvature;   // grad^2 V at the reactant
    double betaN = 0;           // beta / N in inverse energy units
    // Optional orthonormal columns of exact zero modes, such as global ring
    // translations and rotations, excluded with the phase mode.
    Matrix excludedModes;
    // Optional gradient over all bead coordinates of further geometric log
    // factors of the rate, such as a rotational partition function.
    Vector logFactorGradient;
};

// Returns grad_q tr(A grad^2 V(q)) for a symmetric A.
using CurvatureTraceGradient =
    std::function<Vector(const Vector&, const Matrix&)>;

struct Weights {
    // Sites are the N beads followed by the reactant when one is supplied; an
    // empty reactant Hessian drops the reactant site. Energies of all sites
    // precede gradient component k of all sites, for k = 0..d-1.
    Vector channels;
    // d ln k also contains sum_s tr(curvature[s] grad^2 v(site s)).
    std::vector<Matrix> curvature;
    Eigen::Index phaseMode =
        -1;              // index in the spectrum without excluded modes
    Vector phaseVector;  // phase eigenvector over all bead coordinates
    double negativeEigenvalue = 0;
    double phaseEigenvalue = 0;
    double phaseTangentOverlap = 0;
    double orbitLength = 0;
    Matrix pseudoInverse;  // H^+ with the phase mode removed
};

inline Eigen::Index siteChannel(Eigen::Index sites, Eigen::Index site,
                                Eigen::Index component)
{
    return sites * (component + 1) + site;
}

inline Weights logRateWeights(const Ring& ring,
                              const CurvatureTraceGradient& traceGradient)
{
    const auto N = static_cast<Eigen::Index>(ring.beads.size());
    if (N < 4 || !(ring.betaN > 0) || !std::isfinite(ring.betaN) ||
        !traceGradient)
        throw std::invalid_argument(
            "At least four beads, positive beta_N and a curvature derivative "
            "required");
    const Eigen::Index d = ring.beads.front().size();
    const bool hasReactant = ring.reactantHessian.size() != 0;
    if (d == 0 || ring.hessian.rows() != N * d ||
        ring.hessian.cols() != N * d ||
        (hasReactant &&
         (ring.reactant.size() != d || ring.reactantHessian.rows() != N * d ||
          ring.reactantHessian.cols() != N * d ||
          ring.reactantCurvature.rows() != d ||
          ring.reactantCurvature.cols() != d)))
        throw std::invalid_argument(
            "Ring, reactant and Hessian dimensions must match");
    if (ring.excludedModes.size() != 0 &&
        (ring.excludedModes.rows() != N * d ||
         ring.excludedModes.cols() >= N * d - 2 ||
         !ring.excludedModes.allFinite() ||
         !(ring.excludedModes.transpose() * ring.excludedModes)
              .isApprox(Matrix::Identity(ring.excludedModes.cols(),
                                         ring.excludedModes.cols()),
                        1e-10)))
        throw std::invalid_argument(
            "Excluded ring modes must be orthonormal columns");
    if (ring.logFactorGradient.size() != 0 &&
        (ring.logFactorGradient.size() != N * d ||
         !ring.logFactorGradient.allFinite()))
        throw std::invalid_argument(
            "A finite log-factor gradient over all bead coordinates is "
            "required");
    for (const auto& q: ring.beads)
        if (q.size() != d || !q.allFinite())
            throw std::invalid_argument(
                "Finite beads of one dimension required");
    if (!ring.hessian.allFinite() || !ring.reactantHessian.allFinite() ||
        !ring.reactantCurvature.allFinite() || !ring.reactant.allFinite())
        throw std::invalid_argument("Finite ring data required");
    const double scale = std::max(1., ring.hessian.cwiseAbs().maxCoeff());
    if ((ring.hessian - ring.hessian.transpose()).cwiseAbs().maxCoeff() >
        1e-10 * scale)
        throw std::invalid_argument("Symmetric ring Hessian required");

    Weights result;
    // Work in the orthogonal complement Q of the excluded zero modes.
    Matrix Q = Matrix::Identity(N * d, N * d);
    if (ring.excludedModes.size() != 0) {
        Eigen::HouseholderQR<Matrix> qr(ring.excludedModes);
        const Matrix full = qr.householderQ();
        Q = full.rightCols(N * d - ring.excludedModes.cols());
    }
    const Eigen::Index m = Q.cols();
    const Matrix reduced =
        Q.transpose() * (.5 * (ring.hessian + ring.hessian.transpose())) * Q;
    Eigen::SelfAdjointEigenSolver<Matrix> spectrum(reduced);
    if (spectrum.info() != Eigen::Success)
        throw std::runtime_error("Ring Hessian spectrum failed");
    const Vector& lambda = spectrum.eigenvalues();
    const Matrix U = Q * spectrum.eigenvectors();
    // The phase mode is the mode closest to the cyclic orbit tangent. Its
    // eigenvalue is near zero at finite N and may round to either sign.
    Vector tangent(N * d);
    for (Eigen::Index j = 0; j < N; ++j)
        tangent.segment(j * d, d) =
            ring.beads[(j + 1) % N] - ring.beads[(j + N - 1) % N];
    if (!(tangent.norm() > 0))
        throw std::domain_error("A nonconstant orbit is required");
    if (ring.excludedModes.size() != 0)
        tangent -=
            ring.excludedModes * (ring.excludedModes.transpose() * tangent);
    if (!(tangent.norm() > 0))
        throw std::domain_error("The orbit tangent lies in the excluded modes");
    tangent.normalize();
    for (Eigen::Index k = 0; k < m; ++k) {
        const double overlap = std::abs(U.col(k).dot(tangent));
        if (overlap > result.phaseTangentOverlap) {
            result.phaseTangentOverlap = overlap;
            result.phaseMode = k;
        }
    }
    if (result.phaseTangentOverlap < .9)
        throw std::domain_error("No ring mode follows the orbit tangent");
    result.phaseEigenvalue = lambda(result.phaseMode);
    result.phaseVector = U.col(result.phaseMode);
    // Apart from the phase mode, exactly one mode is unstable and the rest
    // are resolved positive curvatures.
    const Eigen::Index unstable = result.phaseMode == 0 ? 1 : 0;
    if (!(lambda(unstable) < 0))
        throw std::domain_error("A ring Hessian of index one is required");
    result.negativeEigenvalue = lambda(unstable);
    const double spectralScale = lambda.cwiseAbs().maxCoeff();
    for (Eigen::Index k = unstable + 1; k < m; ++k) {
        if (k == result.phaseMode) continue;
        if (lambda(k) < 0)
            throw std::domain_error("A ring Hessian of index one is required");
        if (!(lambda(k) > 1e-10 * spectralScale))
            throw std::domain_error(
                "An unresolved zero mode must be supplied as an excluded mode");
    }

    result.pseudoInverse = Matrix::Zero(N * d, N * d);
    for (Eigen::Index k = 0; k < m; ++k)
        if (k != result.phaseMode)
            result.pseudoInverse.noalias() +=
                U.col(k) * U.col(k).transpose() / lambda(k);

    // Linear coefficient of d ln k in the bead displacement dq.
    Vector dqCoefficient = Vector::Zero(N * d);
    for (Eigen::Index j = 0; j < N; ++j) {
        const Vector link = ring.beads[(j + 1) % N] - ring.beads[j];
        const double length = link.norm();
        if (!(length > 0)) throw std::domain_error("Coincident adjacent beads");
        result.orbitLength += length;
    }
    for (Eigen::Index j = 0; j < N; ++j) {
        const Vector link = ring.beads[(j + 1) % N] - ring.beads[j];
        const Vector previous = ring.beads[j] - ring.beads[(j + N - 1) % N];
        dqCoefficient.segment(j * d, d) +=
            (previous / previous.norm() - link / link.norm()) /
            result.orbitLength;
        const Matrix block = result.pseudoInverse.block(j * d, j * d, d, d);
        dqCoefficient.segment(j * d, d) -=
            .5 * traceGradient(ring.beads[j], block);
    }

    if (ring.logFactorGradient.size() != 0)
        dqCoefficient += ring.logFactorGradient;

    // The reactant ring is collapsed at r; each bead shifts by -K^-1 grad v(r).
    Matrix reactantBlock = Matrix::Zero(d, d);
    Vector reactantGradient = Vector::Zero(d);
    if (hasReactant) {
        Eigen::LLT<Matrix> reactantRing(ring.reactantHessian);
        Eigen::LLT<Matrix> reactantPoint(ring.reactantCurvature);
        if (reactantRing.info() != Eigen::Success ||
            reactantPoint.info() != Eigen::Success)
            throw std::domain_error(
                "A positive reactant curvature is required");
        const Matrix reactantInverse =
            reactantRing.solve(Matrix::Identity(N * d, N * d));
        for (Eigen::Index j = 0; j < N; ++j)
            reactantBlock += reactantInverse.block(j * d, j * d, d, d);
        reactantGradient = -.5 * reactantPoint.solve(traceGradient(
                                     ring.reactant, reactantBlock));
    }

    const Eigen::Index sites = hasReactant ? N + 1 : N;
    result.channels = Vector::Zero(sites * (d + 1));
    result.channels.head(N).setConstant(-ring.betaN);
    if (hasReactant) result.channels(N) = ring.betaN * static_cast<double>(N);
    const Vector beadGradient = -result.pseudoInverse * dqCoefficient;
    for (Eigen::Index k = 0; k < d; ++k) {
        for (Eigen::Index j = 0; j < N; ++j)
            result.channels(siteChannel(sites, j, k)) = beadGradient(j * d + k);
        if (hasReactant)
            result.channels(siteChannel(sites, N, k)) = reactantGradient(k);
    }
    result.curvature.reserve(sites);
    for (Eigen::Index j = 0; j < N; ++j)
        result.curvature.push_back(
            -.5 * result.pseudoInverse.block(j * d, j * d, d, d));
    if (hasReactant) result.curvature.push_back(.5 * reactantBlock);
    return result;
}

// Packs energies and gradients of a perturbation at the N beads and the
// reactant into the channel layout of Weights::channels.
inline Vector packChannels(const Vector& energies,
                           const std::vector<Vector>& gradients)
{
    const Eigen::Index sites = energies.size();
    if (sites == 0 || gradients.size() != static_cast<std::size_t>(sites))
        throw std::invalid_argument(
            "One energy and gradient per site required");
    const Eigen::Index d = gradients.front().size();
    Vector packed(sites * (d + 1));
    packed.head(sites) = energies;
    for (Eigen::Index s = 0; s < sites; ++s) {
        if (gradients[s].size() != d)
            throw std::invalid_argument("Gradients of one dimension required");
        for (Eigen::Index k = 0; k < d; ++k)
            packed(siteChannel(sites, s, k)) = gradients[s](k);
    }
    return packed;
}

inline double firstOrder(const Weights& w, const Vector& channels,
                         const std::vector<Matrix>& curvatures = {})
{
    if (channels.size() != w.channels.size() || !channels.allFinite())
        throw std::invalid_argument(
            "Perturbation channels must match the weights");
    double value = w.channels.dot(channels);
    if (!curvatures.empty()) {
        if (curvatures.size() != w.curvature.size())
            throw std::invalid_argument("One curvature per site required");
        for (std::size_t s = 0; s < curvatures.size(); ++s)
            value += w.curvature[s].cwiseProduct(curvatures[s]).sum();
    }
    return value;
}

// Variance of the energy and gradient part of d ln k under a joint Gaussian
// covariance in the channel layout above.
inline double variance(const Weights& w, const Matrix& covariance)
{
    if (covariance.rows() != w.channels.size() ||
        covariance.cols() != w.channels.size() || !covariance.allFinite())
        throw std::invalid_argument(
            "Covariance must match the weight channels");
    return std::max(0., w.channels.dot(covariance * w.channels));
}

// Second-order change of -beta_N U* from the bead gradients g_j of v:
// U* moves by -g^T H^+ g / 2, so ln k moves by +beta_N g^T H^+ g / 2.
inline double secondOrderExponent(const Weights& w, double betaN,
                                  const std::vector<Vector>& beadGradients)
{
    const Eigen::Index n = w.pseudoInverse.rows();
    Vector g(n);
    Eigen::Index offset = 0;
    for (const auto& gj: beadGradients) {
        if (offset + gj.size() > n)
            throw std::invalid_argument("Bead gradients exceed the ring");
        g.segment(offset, gj.size()) = gj;
        offset += gj.size();
    }
    if (offset != n)
        throw std::invalid_argument("One gradient per bead required");
    return .5 * betaN * g.dot(w.pseudoInverse * g);
}
}  // namespace gpr::quantum::ratepost
