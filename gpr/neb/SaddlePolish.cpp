// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#include "SaddlePolish.h"

#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

#include "../optimization/MeasuredCurvatureSpectrum.h"
#include "../optimization/PhysicalCurvatureBasis.h"
#include "../optimization/RichardsonCurvature.h"
#include "../optimization/SmoothedCurvatureSpectrum.h"
#include "../optimization/StationaryCurvature.h"
#include "NEBPath.h"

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

/// Physical mean Hessian at the query geometry, assembled once: a prepared
/// HS-SVD block applied to the identity when the model has one, otherwise the
/// exact kernel matrix or the prepared action's columns.
Eigen::MatrixXd surrogateHessian(ActiveLearningSession& session,
                                 const Eigen::VectorXd& x)
{
    Eigen::MatrixXd H;
    if (!session.gp.calculateMeanHessian(x.transpose(), H)) return {};
    return 0.5 * (H + H.transpose());
}

/// Newton step to the stationary point of the quadratic model, on the
/// allowed Cartesian step space. The remaining cutoff is the machine-epsilon-
/// scaled numerical rank (eps * n * |lambda|_max).
Eigen::VectorXd newtonSaddleStep(const Eigen::MatrixXd& H,
                                 const Eigen::VectorXd& g,
                                 const Eigen::VectorXd& x,
                                 const AtomsConfiguration& configuration,
                                 double* quadratic_correction)
{
    const Eigen::MatrixXd Q = detail::saddlePolishBasis(x, configuration);
    if (H.rows() != x.size() || H.cols() != x.size() || g.size() != x.size() ||
        Q.rows() != x.size() || Q.cols() == 0) {
        if (quadratic_correction != nullptr) *quadratic_correction = 0.0;
        return Eigen::VectorXd::Zero(g.size());
    }
    const Eigen::MatrixXd Hq = Q.transpose() * H * Q;
    const Eigen::VectorXd gq = Q.transpose() * g;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 *
                                                      (Hq + Hq.transpose()));
    const Eigen::VectorXd lambda = es.eigenvalues();
    const Eigen::MatrixXd V = es.eigenvectors();
    if (lambda.size() == 0 || !lambda.allFinite() || !gq.allFinite() ||
        es.info() != Eigen::Success) {
        if (quadratic_correction != nullptr) *quadratic_correction = 0.0;
        return Eigen::VectorXd::Zero(g.size());
    }
    const double lambda_max = lambda.cwiseAbs().maxCoeff();
    const double cutoff = std::numeric_limits<double>::epsilon() *
                          static_cast<double>(H.rows()) * lambda_max;
    Eigen::VectorXd step_q = Eigen::VectorXd::Zero(Q.cols());
    double correction = 0.0;
    for (Eigen::Index i = 0; i < lambda.size(); ++i) {
        if (std::abs(lambda(i)) <= cutoff) continue;
        const double c = V.col(i).dot(gq);
        step_q -= (c / lambda(i)) * V.col(i);
        correction += 0.5 * c * c / lambda(i);
    }
    if (quadratic_correction) *quadratic_correction = correction;
    return Q * step_q;
}

}  // namespace

Eigen::MatrixXd detail::saddlePolishBasis(
    const Eigen::VectorXd& positions,
    const gpr::AtomsConfiguration& configuration)
{
    const Eigen::Index dimension = positions.size();
    if (dimension == 0 || dimension % 3 != 0)
        return Eigen::MatrixXd(dimension, 0);
    const Eigen::Index atoms = dimension / 3;
    if (configuration.is_frozen.size() == 0 &&
        configuration.positions.size() == 0 &&
        configuration.atoms_froz_active.positions.size() == 0 &&
        configuration.atoms_froz_inactive.positions.size() == 0 &&
        !gpr::geometry::cellIsMicLattice(configuration.cell)) {
        return Eigen::MatrixXd::Identity(dimension, dimension);
    }
    if (configuration.positions.size() != 0 &&
        configuration.positions.cols() != dimension)
        throw std::invalid_argument(
            "saddle polish position/configuration dimensions differ");
    if (configuration.is_frozen.size() != atoms)
        throw std::invalid_argument(
            "saddle polish requires one mobility flag per atom");

    bool all_free = true;
    Eigen::Index free_atoms = 0;
    for (Eigen::Index atom = 0; atom < atoms; ++atom) {
        if (configuration.is_frozen(atom) == MOVING_ATOM) {
            ++free_atoms;
        } else {
            all_free = false;
        }
    }
    if (all_free) {
        gpr::Coord geometry(1, dimension);
        geometry.row(0) = positions.transpose();
        return gpr::optim::physicalCurvatureBasis(
            geometry, configuration, true,
            gpr::optim::RigidMotionMetric::Cartesian);
    }

    Eigen::MatrixXd basis = Eigen::MatrixXd::Zero(dimension, 3 * free_atoms);
    Eigen::Index column = 0;
    for (Eigen::Index atom = 0; atom < atoms; ++atom) {
        if (configuration.is_frozen(atom) != MOVING_ATOM) continue;
        for (Eigen::Index axis = 0; axis < 3; ++axis)
            basis(3 * atom + axis, column++) = 1.0;
    }
    return basis;
}

double detail::saddlePolishForceMagnitude(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& gradient,
    const gpr::AtomsConfiguration& configuration)
{
    if (positions.size() != gradient.size())
        return std::numeric_limits<double>::infinity();
    const Eigen::MatrixXd basis =
        detail::saddlePolishBasis(positions, configuration);
    if (basis.rows() != gradient.size())
        return std::numeric_limits<double>::infinity();
    if (basis.cols() == 0) return 0.0;
    const Eigen::VectorXd projected = basis * (basis.transpose() * gradient);
    return saddleForceMagnitude(projected);
}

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

Eigen::VectorXd surrogateEnergyVarianceGradient(ActiveLearningSession& session,
                                                const Eigen::VectorXd& x)
{
    gpr::EigenMatrix covariance;
    session.gp.calculateObservationPosteriorCovariance(x.transpose(),
                                                       covariance);
    if (covariance.rows() != x.size() + 1 ||
        covariance.cols() != x.size() + 1 || !covariance.allFinite())
        return {};
    // Differentiating both arguments on the covariance diagonal gives
    // grad Var[E(x)] = 2 Cov[E(x), grad E(x)].
    return 2.0 * covariance.row(0).tail(x.size()).transpose();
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
    const int ci = detail::climbingStopImage(path);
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
        const auto descend_from_observed_rows = [&]() {
            // A short-range posterior can be flat between its observations.
            // Project nearby observed geometries into the segment plane to
            // propose a descent where the local mean gradient is uninformative.
            const auto& rows = session.training_obs.R;
            if (rows.cols() != x.size()) return false;
            std::vector<std::pair<double, Eigen::Index>> candidates;
            const auto projected = [&](Eigen::Index row) -> Eigen::VectorXd {
                const Eigen::VectorXd offset = rows.row(row).transpose() - mid;
                return mid + offset - tau.dot(offset) * tau;
            };
            for (Eigen::Index row = 0; row < rows.rows(); ++row) {
                const Eigen::VectorXd trial = projected(row);
                if (trial.allFinite() && (trial - mid).norm() <= chord &&
                    !(trial.array() == x.array()).all())
                    candidates.emplace_back((trial - x).squaredNorm(), row);
            }
            std::sort(candidates.begin(), candidates.end());
            for (const auto& candidate: candidates) {
                const Eigen::VectorXd trial = projected(candidate.second);
                const double trial_energy = surrogateEnergy(session, trial);
                if (!std::isfinite(trial_energy) || !(trial_energy < e))
                    continue;
                const double variance = surrogateEnergyVariance(session, trial);
                if (!std::isfinite(variance) || variance > trust_cap) continue;
                x = trial;
                e = trial_energy;
                step = 0.5 * chord;
                return true;
            }
            return false;
        };
        for (int it = 0; it < kMaxRelaxSteps && tol > 0.0 && e > e_ci; ++it) {
            const Eigen::VectorXd g = surrogateGradient(session, x);
            if (g.size() != x.size() || !g.allFinite()) break;
            Eigen::VectorXd f = -(g - g.dot(tau) * tau);
            const double fn = f.norm();
            if (!(fn > tol)) {
                if (descend_from_observed_rows()) continue;
                break;
            }
            f /= fn;
            bool accepted = false;
            const double initial_step = step;
            bool rejected_by_variance = false;
            for (int direction = 0; direction < 2 && !accepted; ++direction) {
                if (direction == 1) {
                    if (!rejected_by_variance) break;
                    Eigen::VectorXd normal =
                        surrogateEnergyVarianceGradient(session, x);
                    if (normal.size() != x.size() || !normal.allFinite()) break;
                    normal -= normal.dot(tau) * tau;
                    const double normal_norm = normal.norm();
                    if (std::getenv("GPR_MIDPOINT_DEBUG"))
                        std::cerr << "[midpoint] seg=" << i
                                  << " energy_direction=" << f.transpose()
                                  << " variance_gradient=" << normal.transpose()
                                  << " cap=" << trust_cap << std::endl;
                    if (!(normal_norm > 0.0)) break;
                    normal /= normal_norm;
                    // The bisector of energy descent and variance descent
                    // decreases both functions to first order. At an active
                    // variance boundary, reducing the length of an outward
                    // energy gradient alone cannot produce a feasible step.
                    f -= normal;
                    const double feasible_norm = f.norm();
                    if (!(feasible_norm >
                          std::sqrt(std::numeric_limits<double>::epsilon())))
                        break;
                    f /= feasible_norm;
                    step = initial_step;
                }
                const double descent = -g.dot(f);
                if (!(descent > 0.0)) break;
                for (int ls = 0; ls < kMaxBacktracks; ++ls) {
                    const Eigen::VectorXd xt = x + step * f;
                    if ((xt.array() == x.array()).all()) break;
                    if ((xt - mid).norm() > chord) {
                        step *= 0.5;
                        continue;
                    }
                    const double et = surrogateEnergy(session, xt);
                    const double vt = surrogateEnergyVariance(session, xt);
                    const bool trusted = std::isfinite(vt) && vt <= trust_cap;
                    if (std::getenv("GPR_MIDPOINT_DEBUG") &&
                        (ls == 0 || ls + 1 == kMaxBacktracks))
                        std::cerr << "[midpoint] seg=" << i
                                  << " direction=" << direction << " ls=" << ls
                                  << " step=" << step << " e=" << e
                                  << " trial=" << et << " variance=" << vt
                                  << " cap=" << trust_cap
                                  << " descent=" << descent << std::endl;
                    rejected_by_variance = rejected_by_variance || !trusted;
                    if (trusted && std::isfinite(et) && et < e &&
                        et <= e - kArmijo * step * descent) {
                        x = xt;
                        e = et;
                        accepted = true;
                        step = std::min(2.0 * step, chord);
                        break;
                    }
                    step *= 0.5;
                }
            }
            if (!accepted) {
                if (descend_from_observed_rows()) continue;
                break;
            }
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
    Eigen::VectorXd measured_above_position;
    while (mid.evaluated && !mid.holds && measured < max_measurements &&
           mid.worst_segment >= 0 && mid.worst_position.size() > 0 &&
           mid.worst_position.allFinite() &&
           !already_measured(mid.worst_position)) {
        const int ci = detail::climbingStopImage(path);
        const double e_ci = path.image(ci).energy;
        const auto [e_true, g_true] =
            detail::evaluateOieOraclePosition(mid.worst_position, oracle);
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
        if (e_true > e_ci) {
            // A true-surface point above the climbing image is conclusive:
            // the band missed the pass in this segment. Relaxing and
            // measuring the midpoint again only spends the budget (dacp2:
            // the certificate's own loop ran out the cell).
            any_measured_above = true;
            measured_above_position = mid.worst_position;
            break;
        }
        mid = certifyBandMidpoints(session, path, force_tol);
    }
    if (mid.evaluated && !mid.holds) {
        mid.true_ridge = any_measured_above;
        mid.measured_position = measured_above_position;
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
        const int ci = detail::climbingStopImage(path);
        const double e_ci = path.image(ci).energy;
        const Eigen::VectorXd x =
            mid.segment_position[static_cast<std::size_t>(target)];
        const auto [e_true, g_true] =
            detail::evaluateOieOraclePosition(x, oracle);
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

double ClimbingImageIndexCertificate::escapeEnergyCeiling(
    double refused_energy) const noexcept
{
    if (verified && std::isfinite(oracle_curvature1) &&
        std::isfinite(oracle_curvature2) && oracle_curvature1 < 0.0 &&
        oracle_curvature2 < 0.0 && std::isfinite(refused_energy)) {
        return refused_energy;
    }
    return std::numeric_limits<double>::infinity();
}

ClimbingImageIndexCertificate certifyClimbingImageIndex(
    const NEBOracle& oracle, ActiveLearningSession& session,
    const Eigen::VectorXd& x_ci, double e_ci, const Eigen::VectorXd& g_ci,
    double hessian_fd_step, double max_move, double force_tol,
    const NEBBatchOracle* batch_oracle, Eigen::Index batch_chunk)
{
    ClimbingImageIndexCertificate out;
    const Eigen::Index n = x_ci.size();
    if (n < 3 || g_ci.size() != n || !(hessian_fd_step > 0.0) ||
        !std::isfinite(hessian_fd_step) || !(force_tol > 0.0)) {
        out.reason = "invalid input";
        return out;
    }
    const Eigen::VectorXd x = detail::broadcastRootVector(x_ci);
    const gpr::Coord positions_row = x.transpose();
    const Eigen::MatrixXd Q =
        gpr::optim::physicalCurvatureBasis(positions_row, session.atoms_config);
    const Eigen::Index dimension = Q.cols();
    if (dimension < 2) {
        out.reason = "fewer than two non-rigid modes";
        return out;
    }

    const double h = hessian_fd_step;
    const Eigen::MatrixXd H = surrogateHessian(session, x);
    if (H.rows() != n || !H.allFinite()) {
        out.reason =
            "surrogate Hessian unavailable (rows=" + std::to_string(H.rows()) +
            ")";
        return out;
    }
    const Eigen::MatrixXd surrogate = Q.transpose() * H * Q;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(surrogate);
    if (es.info() != Eigen::Success) {
        out.reason = "eigensolver failed";
        return out;
    }
    out.evaluated = true;
    out.surrogate_lambda1 = es.eigenvalues()(0);
    out.surrogate_lambda2 = es.eigenvalues()(1);

    // The complete coarse stencil: two calls along every physical direction.
    const int probes = 2 * static_cast<int>(dimension);
    Eigen::MatrixXd positions(n, probes);
    for (Eigen::Index j = 0; j < dimension; ++j) {
        positions.col(2 * j) = x + h * Q.col(j);
        positions.col(2 * j + 1) = x - h * Q.col(j);
    }
    const auto observations = detail::evaluateOwnedOraclePositions(
        positions, oracle, batch_oracle, batch_chunk);
    out.oracle_calls = probes;
    bool valid = true;
    for (int i = 0; i < probes; ++i) {
        if (observations.valid[i]) {
            session.appendObservation(positions.col(i), observations.energy[i],
                                      observations.gradient.row(i).transpose());
        } else {
            valid = false;
        }
    }
    if (!valid) {
        out.reason = "oracle probe failed";
        (void)session.refitGPIfTrainingChanged(false);
        return out;
    }
    out.rounds = static_cast<int>(dimension);
    out.verified = true;

    // The measured columns carry the same error model as the dimer's index
    // certificate: entry by entry, the even stencil residual over the step
    // (the cubic force term the central difference cannot see) above the
    // roundoff of the two gradients, mapped into the physical basis. The
    // surrogate Hessian is the prior of the smoothed spectrum, and the
    // stationarity floor of a mode, sqrt(2 max(b f, 0)) with b its cubic
    // coefficient and f the residual gradient along it, is the curvature
    // below which no stationary point of the measured sign exists.
    const Eigen::MatrixXd Q_sq = Q.array().square().matrix();
    const auto physical_variance =
        [&](const Eigen::VectorXd& cartesian_error) -> Eigen::VectorXd {
        return Q_sq.transpose() * cartesian_error.array().square().matrix();
    };
    const double eps = std::numeric_limits<double>::epsilon();
    // The roundoff floor of a column, as in the dimer's certificate: the
    // scale of the measured actions and of the gradient at the point.
    double action_scale = g_ci.norm();
    for (Eigen::Index j = 0; j < dimension; ++j)
        action_scale =
            std::max(action_scale, (observations.gradient.row(2 * j) -
                                    observations.gradient.row(2 * j + 1))
                                           .norm() /
                                       (2.0 * h));
    const double roundoff_scale = eps * action_scale;
    const auto roundoff_error = [&](const Eigen::VectorXd& g_plus,
                                    const Eigen::VectorXd& g_minus,
                                    double step) -> Eigen::VectorXd {
        if (!(step > 0.0) || !std::isfinite(step) ||
            g_plus.size() != g_minus.size() || !g_plus.allFinite() ||
            !g_minus.allFinite()) {
            return Eigen::VectorXd::Zero(g_plus.size());
        }
        return (eps * (g_plus.array().abs() + g_minus.array().abs()) /
                (2.0 * step))
            .max(roundoff_scale)
            .matrix()
            .eval();
    };
    struct ColumnStencil {
        Eigen::VectorXd coarse_action;  // Cartesian central difference
        Eigen::VectorXd even_residual;
    };
    std::vector<gpr::optim::MeasuredHessianColumn> columns;
    std::vector<ColumnStencil> stencils;
    Eigen::MatrixXd second_differences = Eigen::MatrixXd::Zero(n, dimension);
    columns.reserve(static_cast<std::size_t>(dimension));
    for (Eigen::Index j = 0; j < dimension; ++j) {
        const Eigen::VectorXd g_plus =
            observations.gradient.row(2 * j).transpose();
        const Eigen::VectorXd g_minus =
            observations.gradient.row(2 * j + 1).transpose();
        const Eigen::VectorXd coarse = (g_plus - g_minus) / (2.0 * h);
        const Eigen::VectorXd even = 0.5 * (g_plus + g_minus) - g_ci;
        const Eigen::VectorXd roundoff = roundoff_error(g_plus, g_minus, h);
        Eigen::VectorXd error;
        if (!even.allFinite() || !(h > 0.0) || !std::isfinite(h)) {
            error = Eigen::VectorXd::Zero(even.size());
        } else {
            error = (even.array().abs() / h).max(roundoff.array()).matrix();
        }
        columns.push_back({Eigen::VectorXd::Unit(dimension, j),
                           Q.transpose() * coarse, physical_variance(error),
                           false});
        stencils.push_back({coarse, even});
        second_differences.col(j) = (2.0 / (h * h)) * even;
    }
    // Refinement of a coarse column: two calls at half the step; the
    // Richardson combination is exact through the quartic force term and
    // the difference of the two stencils is the truncation the coarse
    // column carried, entry by entry.
    const auto refine_column = [&](Eigen::Index j) {
        auto& column = columns[static_cast<std::size_t>(j)];
        const auto& stencil = stencils[static_cast<std::size_t>(j)];
        Eigen::MatrixXd pair(n, 2);
        pair.col(0) = x + 0.5 * h * Q.col(j);
        pair.col(1) = x - 0.5 * h * Q.col(j);
        const auto probed = detail::evaluateOwnedOraclePositions(
            pair, oracle, batch_oracle, batch_chunk);
        out.oracle_calls += 2;
        bool probed_valid = true;
        for (int i = 0; i < 2; ++i) {
            if (probed.valid[i])
                session.appendObservation(pair.col(i), probed.energy[i],
                                          probed.gradient.row(i).transpose());
            else
                probed_valid = false;
        }
        if (!probed_valid) return false;
        const Eigen::VectorXd g_plus = probed.gradient.row(0).transpose();
        const Eigen::VectorXd g_minus = probed.gradient.row(1).transpose();
        const Eigen::VectorXd fine = (g_plus - g_minus) / h;
        const Eigen::VectorXd refined =
            (4.0 * fine - stencil.coarse_action) / 3.0;
        const Eigen::VectorXd truncation = (stencil.coarse_action - fine) / 3.0;
        column.action = Q.transpose() * refined;
        column.variance = physical_variance(
            truncation.array()
                .abs()
                .max(roundoff_error(g_plus, g_minus, 0.5 * h).array())
                .matrix());
        column.refined = true;
        std::cout << "[ocineb] index certificate refined column " << j << ": "
                  << Q.col(j).dot(stencil.coarse_action) << " coarse, "
                  << Q.col(j).dot(refined) << " extrapolated, truncation "
                  << Q.col(j).dot(truncation) << std::endl;
        return true;
    };
    const Eigen::VectorXd gradient_physical = Q.transpose() * g_ci;
    gpr::optim::SmoothedCurvatureSpectrum smoothed;
    const auto stationarity_floor = [&](Eigen::Index k) {
        const double b = gpr::optim::axisStencilDirectionalCubic(
            Q, second_differences, Q * smoothed.modes.col(k));
        const double f = gradient_physical.dot(smoothed.modes.col(k));
        return std::sqrt(2.0 * std::max(b * f, 0.0));
    };
    // The resolution of an eigenvalue of the Hessian at this point is its
    // posterior spread: what the validation stencil measures and accepts
    // on. The stationarity floor is reported, not applied (see the
    // dimer's certificate). The irreducible resolution is the best
    // precision a fully refined stencil reaches; a sign inside it is
    // undecidable and no column is refined for it.
    const auto resolution = [&](Eigen::Index k) { return smoothed.spreads(k); };
    const auto irreducible = [&](Eigen::Index k) { return smoothed.floors(k); };
    const auto decidable = [&](Eigen::Index k) {
        const double curvature = smoothed.mean_curvatures(k);
        return curvature * curvature > irreducible(k) * irreducible(k);
    };
    // The verdict on the point: index one; a resolved minimum or a
    // resolved higher-index point, each with the mode to leave along; or
    // a lowest curvature no stencil resolves.
    enum class IndexVerdict {
        Undecided,
        IndexOne,
        Minimum,
        HigherIndex,
        Unresolved,
        Polish
    };
    IndexVerdict verdict = IndexVerdict::Undecided;
    double resolution1 = std::numeric_limits<double>::infinity();
    double resolution2 = std::numeric_limits<double>::infinity();
    while (verdict == IndexVerdict::Undecided) {
        smoothed = gpr::optim::smoothMeasuredCurvature(
            surrogate, columns, smoothed.valid ? &smoothed : nullptr,
            session.gp.mpiContext());
        out.local_spectrum_samples = smoothed.local_samples;
        if (!smoothed.valid) {
            out.reason = "projected eigensolver failed";
            (void)session.refitGPIfTrainingChanged(false);
            return out;
        }
        resolution1 = resolution(0);
        resolution2 = resolution(1);
        // The eigenvalues of the posterior mean Hessian: deterministic,
        // exact for an exact stencil, and within the sampled spread of
        // the sorted-eigenvalue posterior's mean, which the resolution
        // already covers.
        out.oracle_curvature1 = smoothed.mean_curvatures(0);
        out.oracle_curvature2 = smoothed.mean_curvatures(1);
        out.mode1 = Q * smoothed.modes.col(0);
        out.mode2 = Q * smoothed.modes.col(1);
        out.residual1 = h * resolution1;
        out.residual2 = h * resolution2;
        std::cout << "[ocineb] index certificate at energy " << e_ci
                  << ": lowest curvature " << out.oracle_curvature1
                  << " (resolution " << resolution1 << "), second "
                  << out.oracle_curvature2 << " (resolution " << resolution2
                  << ", spread " << smoothed.spreads(1)
                  << ", stationarity floor " << stationarity_floor(1)
                  << ", irreducible " << irreducible(1) << "), calls "
                  << out.oracle_calls << std::endl;
        if (!(out.oracle_curvature1 + resolution1 < 0.0)) {
            if (out.oracle_curvature1 - resolution1 > 0.0) {
                out.reason = "resolved minimum";
                verdict = IndexVerdict::Minimum;
                break;
            }
            // The lowest curvature is not resolved negative: refine the
            // coarse column it overlaps most, when a stencil can decide it.
            const Eigen::Index coarse =
                decidable(0)
                    ? gpr::optim::coarseColumnToRefine(smoothed, columns, 0)
                    : -1;
            if (coarse >= 0 && refine_column(coarse)) continue;
            out.reason = "lowest curvature is unresolved";
            verdict = IndexVerdict::Unresolved;
            break;
        }
        if (out.oracle_curvature2 - resolution2 > 0.0) {
            out.reason = "resolved positive second curvature";
            out.positive_complement_lower_bound =
                out.oracle_curvature2 - resolution2;
            verdict = IndexVerdict::IndexOne;
            break;
        }
        if (out.oracle_curvature2 + resolution2 < 0.0) {
            // Index two at the point; the escape is worth its calls only
            // when the stationary point has index two as well (the
            // cubic model along the mode, see the dimer's certificate).
            const double b = gpr::optim::axisStencilDirectionalCubic(
                Q, second_differences, Q * smoothed.modes.col(1));
            const double f = gradient_physical.dot(smoothed.modes.col(1));
            const double sigma_f = h * smoothed.measured_spreads(1);
            const double sigma_b = 2.0 * sigma_f / (h * h);
            const auto stationary = gpr::optim::stationaryCurvaturePosterior(
                out.oracle_curvature2, resolution2, f, sigma_f, b, sigma_b);
            std::cout << "[ocineb] index certificate: second curvature at the "
                         "stationary point in ["
                      << stationary.lower << ", " << stationary.upper
                      << "], undetermined fraction " << stationary.undetermined
                      << ", force target " << stationary.force_target
                      << std::endl;
            if (stationary.valid && !(stationary.upper < 0.0) &&
                stationary.force_decidable &&
                stationary.force_target < force_tol) {
                out.polish_force_target = stationary.force_target;
                out.reason =
                    "second curvature negative at the point, "
                    "undetermined at the stationary point";
                verdict = IndexVerdict::Polish;
                break;
            }
            out.reason = "resolved negative second curvature";
            verdict = IndexVerdict::HigherIndex;
            break;
        }
        // A refinement decides the sign only when the stencil error, not
        // the irreducible resolution, hides it.
        const Eigen::Index coarse =
            decidable(1)
                ? gpr::optim::coarseColumnToRefine(smoothed, columns, 1)
                : -1;
        if (coarse >= 0 && refine_column(coarse)) continue;
        // Within the irreducible resolution of zero the second curvature's
        // sign is beyond every affordable stencil: no certificate and no
        // escape, as the validation stencil refuses an unresolved mode.
        out.reason = "second curvature unresolved within " +
                     std::to_string(resolution2) + " of zero";
        verdict = IndexVerdict::Unresolved;
    }
    out.certified = verdict == IndexVerdict::IndexOne;
    // A certified index ends the search at this point: no query follows that
    // the stencil rows could inform, and conditioning on them factors a
    // covariance of the band's rows plus two per physical direction. The
    // session's training revision records the appended rows, so a caller
    // that continues conditions or refits before its next query. A refused
    // index continues from this posterior and needs it now.
    if (!out.certified) (void)session.refitGPIfTrainingChanged(false);
    const bool escape = verdict == IndexVerdict::Minimum ||
                        verdict == IndexVerdict::HigherIndex;
    if (out.certified || !(max_move > 0.0) || !escape) return out;

    // Leave the higher-index stationary point along the offending mode
    // (mode 2 when the second curvature is negative, mode 1 when the image
    // is not even a saddle along its lowest mode), toward the side the
    // surrogate ranks lower.
    const Eigen::VectorXd& mode =
        verdict == IndexVerdict::HigherIndex ? out.mode2 : out.mode1;
    const Eigen::VectorXd xa = x + max_move * mode;
    const Eigen::VectorXd xb = x - max_move * mode;
    const double ea = surrogateEnergy(session, xa);
    const double eb = surrogateEnergy(session, xb);
    // The side the surrogate ranks lower; a side without a finite energy
    // is never chosen over one with.
    const bool prefer_b = std::isfinite(eb) && (!std::isfinite(ea) || eb < ea);
    out.displaced_positions = prefer_b ? xb : xa;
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
    if (x0.size() == 0 || g0.size() != x0.size() || !x0.allFinite() ||
        !g0.allFinite() || !(force_tol > 0.0) || !(hessian_fd_step > 0.0)) {
        return out;
    }
    out.initial_force_inf = g0.lpNorm<Eigen::Infinity>();
    out.final_force_inf = out.initial_force_inf;
    out.initial_max_atom_force =
        detail::saddlePolishForceMagnitude(x0, g0, session.atoms_config);
    out.final_max_atom_force = out.initial_max_atom_force;
    out.converged = out.final_max_atom_force <= force_tol;
    if (out.converged) return out;

    Eigen::VectorXd x = x0, g = g0;
    double e = e0;
    for (int step = 0; step < max_steps; ++step) {
        const Eigen::MatrixXd H = surrogateHessian(session, x);
        if (H.size() == 0 || !H.allFinite()) break;
        double correction = 0.0;
        Eigen::VectorXd d =
            newtonSaddleStep(H, g, x, session.atoms_config, &correction);
        out.quadratic_correction = correction;
        const double dmax = d.lpNorm<Eigen::Infinity>();
        if (!(dmax > 0.0) || !std::isfinite(dmax)) break;
        if (max_move > 0.0 && dmax > max_move) d *= max_move / dmax;

        bool accepted = false;
        const double f_before =
            detail::saddlePolishForceMagnitude(x, g, session.atoms_config);
        for (int halving = 0; halving < 2 && !accepted; ++halving) {
            const Eigen::VectorXd x_try = x + d;
            if (!x_try.allFinite()) {
                d *= 0.5;
                continue;
            }
            const auto [e_try, g_try] =
                detail::evaluateOieOraclePosition(x_try, oracle);
            ++out.oracle_calls;
            if (std::isfinite(e_try) && g_try.size() == x.size() &&
                g_try.allFinite()) {
                session.appendObservation(x_try, e_try, g_try);
                (void)session.refitGPIfTrainingChanged(false);
                if (detail::saddlePolishForceMagnitude(
                        x_try, g_try, session.atoms_config) < f_before) {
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
        out.final_max_atom_force =
            detail::saddlePolishForceMagnitude(x, g, session.atoms_config);
        if (out.final_max_atom_force <= force_tol) {
            out.converged = true;
            break;
        }
    }
    // Report the correction the remaining force still hides at the final
    // point, from the surrogate curvature there.
    if (out.steps > 0 || out.oracle_calls > 0) {
        const Eigen::MatrixXd H = surrogateHessian(session, out.positions);
        if (H.size() > 0 && H.allFinite()) {
            double correction = 0.0;
            (void)newtonSaddleStep(H, out.gradient, out.positions,
                                   session.atoms_config, &correction);
            out.quadratic_correction = correction;
        }
    }
    return out;
}

}  // namespace neb
}  // namespace gpr
