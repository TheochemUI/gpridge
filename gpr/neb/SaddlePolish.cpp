// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.
#include "SaddlePolish.h"

#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

namespace gpr {
namespace neb {

namespace {

/// Surrogate mean gradient at x.
Eigen::VectorXd surrogateGradient(ActiveLearningSession& session,
                                  const Eigen::VectorXd& x)
{
    gpr::Observation probe;
    probe.R.resize(1, x.size());
    probe.R.row(0) = x.transpose();
    session.gp.calculatePotentialDispatched(probe);
    if (probe.G.rows() < 1 || probe.G.cols() != x.size()) {
        return Eigen::VectorXd();
    }
    return probe.G.row(0).transpose();
}

/// Central-difference surrogate Hessian, symmetrised.
Eigen::MatrixXd surrogateHessian(ActiveLearningSession& session,
                                 const Eigen::VectorXd& x, double h)
{
    const Eigen::Index n = x.size();
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(n, n);
    Eigen::VectorXd xp = x, xm = x;
    for (Eigen::Index j = 0; j < n; ++j) {
        xp(j) = x(j) + h;
        xm(j) = x(j) - h;
        const Eigen::VectorXd gp = surrogateGradient(session, xp);
        const Eigen::VectorXd gm = surrogateGradient(session, xm);
        xp(j) = x(j);
        xm(j) = x(j);
        if (gp.size() != n || gm.size() != n) return Eigen::MatrixXd();
        H.col(j) = (gp - gm) / (2.0 * h);
    }
    return 0.5 * (H + H.transpose());
}

/// Orthonormal basis of the rigid-body motions (translations and rotations
/// about the centroid) of an N-atom Cartesian geometry, by Gram-Schmidt.
/// A vector that is linearly dependent on the previous ones (a rotation of
/// a linear molecule about its axis) is dropped at the numerical-rank
/// cutoff eps * n * |v|_max, the same convention as below.
Eigen::MatrixXd rigidBodyBasis(const Eigen::VectorXd& x)
{
    const Eigen::Index n = x.size();
    const Eigen::Index n_atoms = n / 3;
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    for (Eigen::Index a = 0; a < n_atoms; ++a)
        centroid += x.segment<3>(3 * a);
    centroid /= static_cast<double>(std::max<Eigen::Index>(n_atoms, 1));
    std::vector<Eigen::VectorXd> raw;
    for (int d = 0; d < 3; ++d) {
        Eigen::VectorXd t = Eigen::VectorXd::Zero(n);
        for (Eigen::Index a = 0; a < n_atoms; ++a)
            t(3 * a + d) = 1.0;
        raw.push_back(t);
    }
    for (int d = 0; d < 3; ++d) {
        Eigen::Vector3d axis = Eigen::Vector3d::Zero();
        axis(d) = 1.0;
        Eigen::VectorXd r = Eigen::VectorXd::Zero(n);
        for (Eigen::Index a = 0; a < n_atoms; ++a) {
            r.segment<3>(3 * a) = axis.cross(x.segment<3>(3 * a) - centroid);
        }
        raw.push_back(r);
    }
    double vmax = 0.0;
    for (const auto& v: raw)
        vmax = std::max(vmax, v.norm());
    const double cutoff =
        std::numeric_limits<double>::epsilon() * static_cast<double>(n) * vmax;
    std::vector<Eigen::VectorXd> basis;
    for (Eigen::VectorXd v: raw) {
        for (const auto& b: basis)
            v -= b.dot(v) * b;
        const double nv = v.norm();
        if (nv > cutoff) basis.push_back(v / nv);
    }
    Eigen::MatrixXd B(n, static_cast<Eigen::Index>(basis.size()));
    for (Eigen::Index k = 0; k < B.cols(); ++k)
        B.col(k) = basis[k];
    return B;
}

/// Newton step to the stationary point of the quadratic model, on the
/// complement of the rigid-body space. Translations and rotations are
/// projected out geometrically (rigidBodyBasis), so the internal
/// eigenvalues are physical; the remaining cutoff is the machine-epsilon-
/// scaled numerical rank (eps * n * |lambda|_max), the same convention as
/// the SVD cutoff in NEBPath, and only the projected-out modes fall below
/// it.
Eigen::VectorXd newtonSaddleStep(const Eigen::MatrixXd& H,
                                 const Eigen::VectorXd& g,
                                 const Eigen::VectorXd& x,
                                 double* quadratic_correction)
{
    const Eigen::MatrixXd B = rigidBodyBasis(x);
    const Eigen::MatrixXd P =
        Eigen::MatrixXd::Identity(H.rows(), H.cols()) - B * B.transpose();
    const Eigen::MatrixXd Hp = P * H * P;
    const Eigen::VectorXd gp = P * g;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Hp);
    const Eigen::VectorXd lambda = es.eigenvalues();
    const Eigen::MatrixXd V = es.eigenvectors();
    const double lambda_max = lambda.cwiseAbs().maxCoeff();
    const double cutoff = std::numeric_limits<double>::epsilon() *
                          static_cast<double>(H.rows()) * lambda_max;
    Eigen::VectorXd step = Eigen::VectorXd::Zero(g.size());
    double correction = 0.0;
    for (Eigen::Index i = 0; i < lambda.size(); ++i) {
        if (std::abs(lambda(i)) <= cutoff) continue;
        const double c = V.col(i).dot(gp);
        step -= (c / lambda(i)) * V.col(i);
        correction -= 0.5 * c * c / lambda(i);
    }
    if (quadratic_correction) *quadratic_correction = correction;
    return step;
}

}  // namespace

namespace {
double surrogateEnergy(ActiveLearningSession& session, const Eigen::VectorXd& x)
{
    gpr::Observation probe;
    probe.R.resize(1, x.size());
    probe.R.row(0) = x.transpose();
    session.gp.calculatePotentialDispatched(probe);
    return (probe.E.size() > 0) ? probe.E(0, 0)
                                : std::numeric_limits<double>::quiet_NaN();
}
double surrogateEnergyVariance(ActiveLearningSession& session,
                               const Eigen::VectorXd& x)
{
    gpr::Observation probe;
    probe.R.resize(1, x.size());
    probe.R.row(0) = x.transpose();
    probe.E.resize(1, 1);
    probe.G.resize(1, x.size());
    session.gp.calculateVarianceDispatched(probe);
    return (probe.E.size() > 0) ? probe.E(0, 0)
                                : std::numeric_limits<double>::quiet_NaN();
}
}  // namespace

BandMidpointCertificate certifyBandMidpoints(ActiveLearningSession& session,
                                             const NEBPath& path,
                                             double force_tol)
{
    // The chord midpoint of two images on a curved path cuts the corner of
    // the valley and climbs its wall, so its surrogate energy exceeds both
    // images with no ridge between them (04_ch3o: four refinement passes
    // and 72 oracle rows spent on such corner cuts). The question is whether
    // the surrogate minimum-energy path between the images rises above the
    // climbing image, so the midpoint is relaxed on the surrogate in the
    // hyperplane perpendicular to the chord, descent with an Armijo
    // backtracking line search and no oracle call, until the in-plane force
    // is below the band tolerance. A ridge the band straddles keeps that
    // valley-floor point above the climbing image; a corner cut drops it to
    // the floor. The point may not wander further than one chord length
    // from the midpoint, beyond which it no longer describes this segment,
    // and a trial point is taken only where the surrogate is trusted: its
    // posterior energy variance no larger than the model noise floor (the
    // acquisition floor of the search) or than the variance at the chord
    // midpoint it started from, so the descent never moves into territory
    // the model knows less well than its starting point. Descent on an
    // untrusted surrogate finds its holes (a synthetic valley fit dropped
    // 250 eV within 0.1 A of the training grid). The descent stops as soon
    // as the point is no higher than the climbing image: the question is
    // answered there.
    BandMidpointCertificate out;
    const int n = path.numImages();
    const int ci = path.highestEnergyImageIndex();
    if (n < 3 || ci <= 0 || ci >= n - 1) return out;
    const double e_ci = path.image(ci).energy;
    if (!std::isfinite(e_ci)) return out;
    const double tol =
        (std::isfinite(force_tol) && force_tol > 0.0) ? force_tol : 0.0;
    constexpr int kMaxRelaxSteps = 200;
    constexpr int kMaxBacktracks = 24;
    constexpr double kArmijo = 1e-4;
    constexpr double kEnergyConfidence = 2.0;
    const double variance_floor = std::max(0.0, session.gp.getSigma2());
    out.evaluated = true;
    out.holds = true;
    out.excess = -std::numeric_limits<double>::infinity();
    double worst_upper_excess = -std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    out.segment_excess.assign(static_cast<std::size_t>(n - 1), nan);
    out.segment_raw_excess.assign(static_cast<std::size_t>(n - 1), nan);
    out.segment_variance.assign(static_cast<std::size_t>(n - 1), nan);
    out.segment_position.assign(static_cast<std::size_t>(n - 1),
                                Eigen::VectorXd());
    for (int i = 0; i + 1 < n; ++i) {
        const Eigen::VectorXd& a = path.image(i).positions;
        const Eigen::VectorXd& b = path.image(i + 1).positions;
        if (a.size() != b.size() || a.size() == 0) continue;
        Eigen::VectorXd tau = b - a;
        const double chord = tau.norm();
        if (!(chord > 0.0) || !std::isfinite(chord)) continue;
        tau /= chord;
        const Eigen::VectorXd mid = 0.5 * (a + b);
        Eigen::VectorXd x = mid;
        double e = surrogateEnergy(session, x);
        if (!std::isfinite(e)) continue;
        const double e_raw = e;
        const double v_mid = surrogateEnergyVariance(session, mid);
        const double trust_cap = std::isfinite(v_mid)
                                     ? std::max(variance_floor, v_mid)
                                     : variance_floor;
        double step = 0.5 * chord;
        for (int it = 0; it < kMaxRelaxSteps && tol > 0.0 && e > e_ci; ++it) {
            const Eigen::VectorXd g = surrogateGradient(session, x);
            if (g.size() != x.size() || !g.allFinite()) break;
            Eigen::VectorXd f = -(g - g.dot(tau) * tau);
            const double fn = f.norm();
            if (!(fn > tol)) break;
            f /= fn;
            bool accepted = false;
            for (int ls = 0; ls < kMaxBacktracks; ++ls) {
                const Eigen::VectorXd xt = x + step * f;
                if ((xt - mid).norm() > chord) {
                    step *= 0.5;
                    continue;
                }
                const double et = surrogateEnergy(session, xt);
                const double vt = surrogateEnergyVariance(session, xt);
                const bool trusted = std::isfinite(vt) && vt <= trust_cap;
                if (trusted && std::isfinite(et) &&
                    et <= e - kArmijo * step * fn) {
                    x = xt;
                    e = et;
                    accepted = true;
                    step = std::min(2.0 * step, chord);
                    break;
                }
                step *= 0.5;
            }
            if (!accepted) break;
            if (std::getenv("GPR_MIDPOINT_DEBUG")) {
                std::cerr << "[midpoint] seg=" << i << " it=" << it
                          << " e=" << e << " fn=" << fn << " step=" << step
                          << " disp=" << (x - mid).norm() << " chord=" << chord
                          << std::endl;
            }
        }
        if (std::getenv("GPR_MIDPOINT_DEBUG")) {
            std::cerr
                << "[midpoint] seg=" << i << " final e=" << e
                << " e_ci=" << e_ci
                << " e_raw=" << surrogateEnergy(session, mid)
                << " variance=" << surrogateEnergyVariance(session, x)
                << " magn="
                << session.gp.getSexpAtCovarianceFunction().getMagnSigma2()
                << " lengths="
                << session.gp.getSexpAtCovarianceFunction().getLengthScaleRef()
                << std::endl;
        }
        const double excess = e - e_ci;
        const double v_x = surrogateEnergyVariance(session, x);
        // A mean below the climbing image cannot certify an unsampled gap
        // whose posterior still permits a higher barrier. The measured
        // certificate resolves these two-standard-deviation upper bounds.
        const double uncertainty =
            std::isfinite(v_x)
                ? kEnergyConfidence *
                      std::sqrt(std::max(0.0, v_x - variance_floor))
                : std::numeric_limits<double>::infinity();
        const double upper_excess = excess + uncertainty;
        out.segment_excess[static_cast<std::size_t>(i)] = excess;
        out.segment_raw_excess[static_cast<std::size_t>(i)] = e_raw - e_ci;
        out.segment_variance[static_cast<std::size_t>(i)] = v_x;
        out.segment_position[static_cast<std::size_t>(i)] = x;
        if (upper_excess > worst_upper_excess) {
            worst_upper_excess = upper_excess;
            out.excess = excess;
            out.raw_excess = e_raw - e_ci;
            out.worst_segment = i;
            out.worst_position = x;
            out.worst_variance = v_x;
        }
        if (upper_excess > 0.0) out.holds = false;
    }
    if (!std::isfinite(out.excess)) out.excess = 0.0;
    return out;
}

BandMidpointCertificate certifyBandMidpointsMeasured(
    ActiveLearningSession& session, const NEBPath& path, double force_tol,
    NEBOracle& oracle, int max_measurements, int* oracle_calls)
{
    BandMidpointCertificate mid =
        certifyBandMidpoints(session, path, force_tol);
    int measured = 0;
    // A measured energy above the climbing image does not prove a ridge:
    // the surrogate-relaxed point need not be the true in-plane minimum.
    // The row corrects the surrogate and the certificate is re-run; the
    // refusal stands only when the corrected surrogate still shows the
    // ridge (04_ch3o: one measured excess of 0.097 eV read as a ridge
    // would have bought a refinement pass the certificate did not need).
    // Each row carries the true gradient at the relaxed point, so the
    // loop is a measured in-plane descent: the corrected surrogate relaxes
    // to a new point and that is measured next, up to max_measurements
    // rows (one per segment). Only an exactly repeated position is stuck
    // (04_ch3o: a 1e-3 A radius stopped the descent after two rows 0.1 eV
    // above the climbing image and bought a refinement pass instead).
    std::vector<Eigen::VectorXd> measured_at;
    auto already_measured = [&](const Eigen::VectorXd& x) {
        for (const auto& m: measured_at)
            if (m.size() == x.size() && (m - x).norm() < 1e-6) return true;
        return false;
    };
    bool any_measured_above = false;
    while (mid.evaluated && !mid.holds && measured < max_measurements &&
           mid.worst_segment >= 0 && mid.worst_position.size() > 0 &&
           mid.worst_position.allFinite() &&
           !already_measured(mid.worst_position)) {
        const int ci = path.highestEnergyImageIndex();
        const double e_ci = path.image(ci).energy;
        const auto [e_true, g_true] = oracle(mid.worst_position);
        ++measured;
        if (oracle_calls != nullptr) ++(*oracle_calls);
        if (!std::isfinite(e_true) ||
            g_true.size() != mid.worst_position.size() || !g_true.allFinite())
            break;
        measured_at.push_back(mid.worst_position);
        session.appendObservation(mid.worst_position, e_true, g_true);
        (void)session.refitGPIfTrainingChanged(/*reinit_seeds=*/false);
        std::cout << "[ocineb] midpoint measured: seg=" << mid.worst_segment
                  << " e_true-e_ci=" << (e_true - e_ci)
                  << " surrogate_excess=" << mid.excess
                  << " variance=" << mid.worst_variance << std::endl;
        if (e_true > e_ci) any_measured_above = true;
        mid = certifyBandMidpoints(session, path, force_tol);
    }
    if (mid.evaluated && !mid.holds) {
        mid.true_ridge = any_measured_above;
        mid.measurements = measured;
        return mid;
    }
    // A hump the relaxation slid off: the raw chord midpoint lay above the
    // climbing image and the relaxed point below it, in a region the
    // surrogate has no row for. Verify the valley before trusting it.
    const double noise_floor = std::max(0.0, session.gp.getSigma2());
    std::vector<char> verified(mid.segment_excess.size(), 0);
    while (mid.evaluated && mid.holds && measured < max_measurements) {
        int target = -1;
        double worst_raw = 0.0;
        for (std::size_t i = 0; i < mid.segment_excess.size(); ++i) {
            if (verified[i]) continue;
            const double raw = mid.segment_raw_excess[i];
            const double rel = mid.segment_excess[i];
            const double var = mid.segment_variance[i];
            if (!std::isfinite(raw) || !std::isfinite(rel) || !(raw > 0.0) ||
                !(rel <= 0.0) || mid.segment_position[i].size() == 0)
                continue;
            if (std::isfinite(var) && var <= noise_floor) continue;
            if (raw > worst_raw) {
                worst_raw = raw;
                target = static_cast<int>(i);
            }
        }
        if (target < 0) break;
        verified[static_cast<std::size_t>(target)] = 1;
        const int ci = path.highestEnergyImageIndex();
        const double e_ci = path.image(ci).energy;
        const Eigen::VectorXd x =
            mid.segment_position[static_cast<std::size_t>(target)];
        const auto [e_true, g_true] = oracle(x);
        ++measured;
        if (oracle_calls != nullptr) ++(*oracle_calls);
        if (!std::isfinite(e_true) || g_true.size() != x.size() ||
            !g_true.allFinite())
            break;
        session.appendObservation(x, e_true, g_true);
        (void)session.refitGPIfTrainingChanged(/*reinit_seeds=*/false);
        std::cout << "[ocineb] midpoint verified: seg=" << target
                  << " raw_excess=" << worst_raw
                  << " e_true-e_ci=" << (e_true - e_ci) << " variance="
                  << mid.segment_variance[static_cast<std::size_t>(target)]
                  << std::endl;
        if (e_true > e_ci) any_measured_above = true;
        // The row corrects the surrogate; the certificate decides again.
        const BandMidpointCertificate again =
            certifyBandMidpoints(session, path, force_tol);
        if (again.evaluated) {
            mid = again;
            if (mid.segment_excess.size() != verified.size())
                verified.assign(mid.segment_excess.size(), 0);
        }
        if (!mid.holds) {
            // A corrected surrogate that now refuses goes back through the
            // refusal loop above only via the caller's next certificate
            // call; report the refusal as measured.
            mid.true_ridge = any_measured_above;
            break;
        }
    }
    mid.measurements = measured;
    return mid;
}

ClimbingImageIndexCertificate certifyClimbingImageIndex(
    const NEBOracle& oracle, ActiveLearningSession& session,
    const Eigen::VectorXd& x_ci, double e_ci, const Eigen::VectorXd& g_ci,
    double hessian_fd_step, double max_move, double force_tol)
{
    ClimbingImageIndexCertificate out;
    const Eigen::Index n = x_ci.size();
    (void)e_ci;
    if (n < 3 || g_ci.size() != n || !(hessian_fd_step > 0.0) ||
        !std::isfinite(hessian_fd_step) || !(force_tol > 0.0)) {
        out.reason = "invalid input";
        return out;
    }
    const Eigen::MatrixXd B = rigidBodyBasis(x_ci);
    Eigen::MatrixXd P = Eigen::MatrixXd::Identity(n, n);
    if (B.cols() > 0) P -= B * B.transpose();
    const double h = hessian_fd_step;
    // force_tol gates only the argument check above: the index is decided
    // by exhausting the projected space, not by a residual threshold.
    (void)force_tol;

    // Oracle Hessian-vector product along a unit direction v (central).
    auto oracle_hv = [&](const Eigen::VectorXd& v, Eigen::VectorXd& Hv) {
        const Eigen::VectorXd xp = x_ci + h * v;
        const Eigen::VectorXd xm = x_ci - h * v;
        const auto [ep, gp] = oracle(xp);
        const auto [em, gm] = oracle(xm);
        out.oracle_calls += 2;
        bool ok = true;
        if (std::isfinite(ep) && gp.size() == n)
            session.appendObservation(xp, ep, gp);
        else
            ok = false;
        if (std::isfinite(em) && gm.size() == n)
            session.appendObservation(xm, em, gm);
        else
            ok = false;
        if (!ok) return false;
        Hv = P * ((gp - gm) / (2.0 * h));
        return Hv.allFinite();
    };

    // Surrogate eigenpairs are only starting vectors. Verifying an eigenpair
    // on the oracle does not verify its rank in the spectrum (24_h2cnh: the
    // surrogate's v2 was a true eigenvector at +2.6 while the true second
    // eigenvalue is -4.3 along a direction the surrogate had never seen).
    // The lowest Ritz value of any Krylov space is an upper bound on
    // lambda_1 (Rayleigh-Ritz), so a negative Ritz value proves the saddle
    // has a descent direction; but a LOWER bound on lambda_2, which is what
    // "no second negative curvature" needs, cannot come from a Krylov space
    // that has not seen every direction: a negative curvature can hide in
    // the unexplored complement. The certificate therefore tridiagonalises
    // the projected Hessian to exhaustion (3N minus the rigid modes
    // Hessian-vector products, two oracle calls each, full
    // reorthogonalisation), after which the Ritz values are the eigenvalues
    // of the projected Hessian up to the central-difference error; the only
    // early exit is an invariant subspace found to roundoff.
    const Eigen::MatrixXd H = surrogateHessian(session, x_ci, hessian_fd_step);
    if (H.rows() != n || !H.allFinite()) {
        out.reason =
            "surrogate Hessian unavailable (rows=" + std::to_string(H.rows()) +
            ")";
        return out;
    }
    const Eigen::MatrixXd Hp = P * H * P;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Hp);
    if (es.info() != Eigen::Success) {
        out.reason = "eigensolver failed";
        return out;
    }
    std::vector<Eigen::Index> picked;
    for (Eigen::Index k = 0; k < n && picked.size() < 2; ++k) {
        const Eigen::VectorXd v = es.eigenvectors().col(k);
        const double rigid_weight =
            (B.cols() > 0) ? (B.transpose() * v).norm() : 0.0;
        if (rigid_weight > 0.5) continue;
        picked.push_back(k);
    }
    if (picked.size() < 2) {
        out.reason =
            "fewer than two non-rigid modes (|H|=" + std::to_string(H.norm()) +
            ")";
        return out;
    }
    out.evaluated = true;
    out.surrogate_lambda1 = es.eigenvalues()(picked[0]);
    out.surrogate_lambda2 = es.eigenvalues()(picked[1]);

    // Lanczos tridiagonalisation of P H P on the oracle, started from the
    // surrogate's lowest mode so the first Ritz value is already a tight
    // upper bound on lambda_1, run over the whole non-rigid subspace.
    const int subspace_dim = static_cast<int>(n - B.cols());
    std::vector<Eigen::VectorXd> Q;
    std::vector<double> alpha, beta;
    Eigen::VectorXd q = P * es.eigenvectors().col(picked[0]);
    if (!(q.norm() > 0.0)) {
        out.reason = "surrogate lowest mode is rigid";
        return out;
    }
    q /= q.norm();
    bool probe_ok = true;
    bool invariant = false;
    Eigen::VectorXd w;
    for (int j = 0; j < subspace_dim; ++j) {
        Q.push_back(q);
        if (!oracle_hv(q, w)) {
            probe_ok = false;
            break;
        }
        w = P * w;
        alpha.push_back(q.dot(w));
        // Full reorthogonalisation (dimensions are small).
        for (const auto& qi: Q)
            w -= qi * qi.dot(w);
        for (const auto& qi: Q)
            w -= qi * qi.dot(w);
        const double b_j = w.norm();
        double alpha_scale = 0.0;
        for (double a: alpha)
            alpha_scale = std::max(alpha_scale, std::abs(a));
        // An invariant subspace to working precision: the Krylov space is
        // exhausted early and the Ritz values are exact on it; the
        // complement then carries no coupling to the explored modes, so
        // its curvatures are found from a fresh start below.
        if (b_j <= static_cast<double>(n) *
                       std::numeric_limits<double>::epsilon() * alpha_scale) {
            invariant = true;
            if (static_cast<int>(Q.size()) >= subspace_dim) break;
            // Restart in the complement of what has been seen.
            Eigen::VectorXd r = P * Eigen::VectorXd::Ones(n);
            for (const auto& qi: Q)
                r -= qi * qi.dot(r);
            for (const auto& qi: Q)
                r -= qi * qi.dot(r);
            if (!(r.norm() > 0.0)) break;
            beta.push_back(0.0);
            q = r / r.norm();
            continue;
        }
        beta.push_back(b_j);
        q = w / b_j;
    }
    if (!probe_ok) {
        out.reason = "oracle probe failed";
        (void)session.refitGPIfTrainingChanged(false);
        return out;
    }
    const int m = static_cast<int>(alpha.size());
    Eigen::MatrixXd T = Eigen::MatrixXd::Zero(m, m);
    for (int i = 0; i < m; ++i) {
        T(i, i) = alpha[static_cast<std::size_t>(i)];
        if (i > 0) {
            T(i, i - 1) = beta[static_cast<std::size_t>(i - 1)];
            T(i - 1, i) = beta[static_cast<std::size_t>(i - 1)];
        }
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> et(T);
    if (et.info() != Eigen::Success || m < 2) {
        out.reason = "tridiagonal eigensolver failed";
        (void)session.refitGPIfTrainingChanged(false);
        return out;
    }
    auto ritz_vector = [&](int k) {
        Eigen::VectorXd y = Eigen::VectorXd::Zero(n);
        for (int i = 0; i < m; ++i)
            y += Q[static_cast<std::size_t>(i)] * et.eigenvectors()(i, k);
        const double yn = y.norm();
        if (yn > 0.0) y /= yn;
        return y;
    };
    out.mode1 = ritz_vector(0);
    out.mode2 = ritz_vector(1);
    out.oracle_curvature1 = et.eigenvalues()(0);
    out.oracle_curvature2 = et.eigenvalues()(1);
    {
        // The Lanczos residual of a Ritz pair is the last off-diagonal
        // element times the eigenvector's last component; it vanishes once
        // the space is spanned and is reported (times the probe step, a
        // force) so the log shows what the exhaustion left.
        const double b_m = (static_cast<int>(beta.size()) >= m)
                               ? beta[static_cast<std::size_t>(m - 1)]
                               : 0.0;
        out.residual1 = b_m * std::abs(et.eigenvectors()(m - 1, 0)) * h;
        out.residual2 = b_m * std::abs(et.eigenvectors()(m - 1, 1)) * h;
    }
    out.rounds = m;
    out.verified = (m >= subspace_dim) || invariant;
    (void)session.refitGPIfTrainingChanged(false);

    out.certified = out.verified && std::isfinite(out.oracle_curvature1) &&
                    std::isfinite(out.oracle_curvature2) &&
                    out.oracle_curvature1 < 0.0 &&
                    !(out.oracle_curvature2 < 0.0);
    if (out.certified || !(max_move > 0.0)) return out;

    // Leave the higher-index stationary point along the offending mode
    // (mode 2 when the second curvature is negative, mode 1 when the image
    // is not even a saddle along its lowest mode), toward the side the
    // surrogate ranks lower.
    const Eigen::VectorXd& mode =
        (std::isfinite(out.oracle_curvature2) && out.oracle_curvature2 < 0.0)
            ? out.mode2
            : out.mode1;
    const Eigen::VectorXd xa = x_ci + max_move * mode;
    const Eigen::VectorXd xb = x_ci - max_move * mode;
    const double ea = surrogateEnergy(session, xa);
    const double eb = surrogateEnergy(session, xb);
    out.displaced_positions = (std::isfinite(eb) && eb < ea) ? xb : xa;
    return out;
}

SaddlePolishResult polishSaddleOnSurrogate(
    const NEBOracle& oracle, ActiveLearningSession& session,
    const Eigen::VectorXd& x0, double e0, const Eigen::VectorXd& g0,
    double force_tol, int max_steps, double max_move, double hessian_fd_step)
{
    SaddlePolishResult out;
    out.positions = x0;
    out.energy = e0;
    out.gradient = g0;
    if (x0.size() == 0 || g0.size() != x0.size() || !g0.allFinite() ||
        !(force_tol > 0.0) || !(hessian_fd_step > 0.0)) {
        return out;
    }
    out.initial_force_inf = g0.lpNorm<Eigen::Infinity>();
    out.final_force_inf = out.initial_force_inf;
    out.converged = out.final_force_inf <= force_tol;
    if (out.converged) return out;

    Eigen::VectorXd x = x0, g = g0;
    double e = e0;
    for (int step = 0; step < max_steps; ++step) {
        const Eigen::MatrixXd H = surrogateHessian(session, x, hessian_fd_step);
        if (H.size() == 0 || !H.allFinite()) break;
        double correction = 0.0;
        Eigen::VectorXd d = newtonSaddleStep(H, g, x, &correction);
        out.quadratic_correction = correction;
        const double dmax = d.lpNorm<Eigen::Infinity>();
        if (!(dmax > 0.0) || !std::isfinite(dmax)) break;
        if (max_move > 0.0 && dmax > max_move) d *= max_move / dmax;

        bool accepted = false;
        const double f_before = g.lpNorm<Eigen::Infinity>();
        for (int halving = 0; halving < 2 && !accepted; ++halving) {
            const Eigen::VectorXd x_try = x + d;
            const auto [e_try, g_try] = oracle(x_try);
            ++out.oracle_calls;
            if (g_try.size() == x.size() && g_try.allFinite()) {
                session.appendObservation(x_try, e_try, g_try);
                (void)session.refitGPIfTrainingChanged(false);
                if (g_try.lpNorm<Eigen::Infinity>() < f_before) {
                    x = x_try;
                    e = e_try;
                    g = g_try;
                    accepted = true;
                }
            }
            if (!accepted) d *= 0.5;
        }
        if (!accepted) break;
        ++out.steps;
        out.positions = x;
        out.energy = e;
        out.gradient = g;
        out.final_force_inf = g.lpNorm<Eigen::Infinity>();
        if (out.final_force_inf <= force_tol) {
            out.converged = true;
            break;
        }
    }
    // Report the correction the remaining force still hides at the final
    // point, from the surrogate curvature there.
    if (out.steps > 0 || out.oracle_calls > 0) {
        const Eigen::MatrixXd H =
            surrogateHessian(session, out.positions, hessian_fd_step);
        if (H.size() > 0 && H.allFinite()) {
            double correction = 0.0;
            (void)newtonSaddleStep(H, out.gradient, out.positions, &correction);
            out.quadratic_correction = correction;
        }
    }
    return out;
}

}  // namespace neb
}  // namespace gpr
