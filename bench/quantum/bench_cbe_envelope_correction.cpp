// SPDX-License-Identifier: MIT
// Envelope correction of a ring-polymer instanton converged on a GP mean.
//
// The native CBE ring and a ring converged on a molecular GP trained at the
// seed beads are compared through the rate numerator
//   F = ln L_Q + ln det(I)/2 - ln|det' H|/2 - beta_N U,
// where I is the inertia tensor of the ring supermolecule and det' excludes
// the six rigid ring modes and the phase mode. One native batch at the GP
// beads (energy, gradient, Hessian) then gives three estimates of the native
// F: GP energies with native Hessians, native energies with native Hessians
// at the GP ring, and the first-order envelope correction of the GP F.
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <numbers>
#include <random>

#include "gpr/potentials/CbeMethaneOracle.h"
#include "gpr/quantum/GPLineIntegralNEB.h"
#include "gpr/quantum/InstantonRatePosterior.h"

using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
namespace rp = gpr::quantum::ratepost;

namespace {
constexpr Eigen::Index D = 18;

struct Surface {
    std::function<double(const V&)> energy;
    std::function<V(const V&)> gradient;
    std::function<M(const V&)> hessian;
};

struct RingModel {
    double betaN;
    double spring() const
    {
        return 1 / (betaN * betaN);
    }
};

double ringEnergy(const Surface& s, const RingModel& r, const std::vector<V>& q)
{
    const auto N = q.size();
    double U = 0;
    for (std::size_t j = 0; j < N; ++j)
        U += .5 * r.spring() * (q[(j + 1) % N] - q[j]).squaredNorm() +
             s.energy(q[j]);
    return U;
}

V ringGradient(const Surface& s, const RingModel& r, const std::vector<V>& q)
{
    const auto N = static_cast<Eigen::Index>(q.size());
    V g(N * D);
    for (Eigen::Index j = 0; j < N; ++j)
        g.segment(j * D, D) =
            r.spring() * (2 * q[j] - q[(j + 1) % N] - q[(j + N - 1) % N]) +
            s.gradient(q[j]);
    return g;
}

M ringHessian(const std::vector<M>& beadHessians, const RingModel& r)
{
    const auto N = static_cast<Eigen::Index>(beadHessians.size());
    M H = M::Zero(N * D, N * D);
    for (Eigen::Index j = 0; j < N; ++j) {
        H.block(j * D, j * D, D, D) =
            beadHessians[j] + 2 * r.spring() * M::Identity(D, D);
        H.block(j * D, ((j + 1) % N) * D, D, D) -=
            r.spring() * M::Identity(D, D);
        H.block(j * D, ((j + N - 1) % N) * D, D, D) -=
            r.spring() * M::Identity(D, D);
    }
    return .5 * (H + H.transpose());
}

std::vector<M> beadHessians(const Surface& s, const std::vector<V>& q)
{
    std::vector<M> result;
    for (const auto& x: q)
        result.push_back(s.hessian(x));
    return result;
}

// Orthonormal global translations and rotations of the ring in mass
// coordinates.
M rigidModes(const std::vector<V>& q, const MassMetric& metric)
{
    const auto N = static_cast<Eigen::Index>(q.size());
    const V roots = metric.roots();
    std::vector<V> x;
    V centre = V::Zero(3);
    double mass = 0;
    for (const auto& p: q) {
        x.push_back(metric.physical(p));
        for (int a = 0; a < 6; ++a) {
            centre += roots(3 * a) * roots(3 * a) * x.back().segment<3>(3 * a);
            mass += roots(3 * a) * roots(3 * a);
        }
    }
    centre /= mass;
    M modes = M::Zero(N * D, 6);
    for (Eigen::Index j = 0; j < N; ++j)
        for (int a = 0; a < 6; ++a) {
            const double root = roots(3 * a);
            const Eigen::Vector3d r = x[j].segment<3>(3 * a) - centre;
            for (int k = 0; k < 3; ++k) {
                modes(j * D + 3 * a + k, k) = root;
                Eigen::Vector3d axis = Eigen::Vector3d::Zero();
                axis(k) = 1;
                modes.block(j * D + 3 * a, 3 + k, 3, 1) = root * axis.cross(r);
            }
        }
    Eigen::HouseholderQR<M> qr(modes);
    return qr.householderQ() * M::Identity(N * D, 6);
}

// ln det(I)/2 of the ring supermolecule with masses m/N.
double logInertia(const std::vector<V>& q, const MassMetric& metric)
{
    const V roots = metric.roots();
    const double N = static_cast<double>(q.size());
    Eigen::Vector3d centre = Eigen::Vector3d::Zero();
    double mass = 0;
    std::vector<V> x;
    for (const auto& p: q) {
        x.push_back(metric.physical(p));
        for (int a = 0; a < 6; ++a) {
            const double m = roots(3 * a) * roots(3 * a) / N;
            centre += m * x.back().segment<3>(3 * a);
            mass += m;
        }
    }
    centre /= mass;
    Eigen::Matrix3d I = Eigen::Matrix3d::Zero();
    for (const auto& p: x)
        for (int a = 0; a < 6; ++a) {
            const double m = roots(3 * a) * roots(3 * a) / N;
            const Eigen::Vector3d r = p.segment<3>(3 * a) - centre;
            I += m * (r.squaredNorm() * Eigen::Matrix3d::Identity() -
                      r * r.transpose());
        }
    return .5 * std::log(I.determinant());
}

V logInertiaGradient(const std::vector<V>& q, const MassMetric& metric)
{
    const auto N = static_cast<Eigen::Index>(q.size());
    V g(N * D);
    const double h = 1e-4;
    for (Eigen::Index j = 0; j < N; ++j)
        for (Eigen::Index k = 0; k < D; ++k) {
            auto p = q, m = q;
            p[j](k) += h;
            m[j](k) -= h;
            g(j * D + k) =
                (logInertia(p, metric) - logInertia(m, metric)) / (2 * h);
        }
    return g;
}

double orbitLength(const std::vector<V>& q)
{
    double L = 0;
    for (std::size_t j = 0; j < q.size(); ++j)
        L += (q[(j + 1) % q.size()] - q[j]).norm();
    return L;
}

struct Spectrum {
    double logDetPrime = 0;
    std::vector<double> lowest;
    int negative = 0;
    Eigen::Index phase = -1;
    double phaseOverlap = 0;
};

Spectrum spectrum(const M& H, const std::vector<V>& q, const M& rigid)
{
    const auto N = static_cast<Eigen::Index>(q.size());
    Eigen::HouseholderQR<M> qr(rigid);
    const M full = qr.householderQ();
    const M Q = full.rightCols(N * D - rigid.cols());
    Eigen::SelfAdjointEigenSolver<M> s(Q.transpose() * H * Q);
    V tangent(N * D);
    for (Eigen::Index j = 0; j < N; ++j)
        tangent.segment(j * D, D) = q[(j + 1) % N] - q[(j + N - 1) % N];
    tangent -= rigid * (rigid.transpose() * tangent);
    tangent.normalize();
    const M U = Q * s.eigenvectors();
    Spectrum result;
    for (Eigen::Index k = 0; k < U.cols(); ++k) {
        const double overlap = std::abs(U.col(k).dot(tangent));
        if (overlap > result.phaseOverlap)
            result.phaseOverlap = overlap, result.phase = k;
    }
    for (Eigen::Index k = 0; k < std::min<Eigen::Index>(4, U.cols()); ++k)
        result.lowest.push_back(s.eigenvalues()(k));
    for (Eigen::Index k = 0; k < U.cols(); ++k) {
        if (k != result.phase && s.eigenvalues()(k) < 0) ++result.negative;
        if (k != result.phase)
            result.logDetPrime += std::log(std::abs(s.eigenvalues()(k)));
    }
    return result;
}

// Newton iteration on the ring with rigid and phase modes held fixed.
struct Solve {
    std::vector<V> q;
    bool converged = false;
    int iterations = 0;
    double residual = 0;
};

Solve solveRing(const Surface& s, const RingModel& r, std::vector<V> q,
                const MassMetric& metric, double tolerance, int maximum)
{
    Solve out;
    const auto N = static_cast<Eigen::Index>(q.size());
    for (out.iterations = 0; out.iterations < maximum; ++out.iterations) {
        const M rigid = rigidModes(q, metric);
        V g = ringGradient(s, r, q);
        g -= rigid * (rigid.transpose() * g);
        out.residual = g.norm();
        if (out.residual < tolerance) {
            out.converged = true;
            break;
        }
        const M H = ringHessian(beadHessians(s, q), r);
        Eigen::HouseholderQR<M> qr(rigid);
        const M full = qr.householderQ();
        const M Q = full.rightCols(N * D - 6);
        Eigen::SelfAdjointEigenSolver<M> e(Q.transpose() * H * Q);
        V tangent(N * D);
        for (Eigen::Index j = 0; j < N; ++j)
            tangent.segment(j * D, D) = q[(j + 1) % N] - q[(j + N - 1) % N];
        tangent.normalize();
        const M U = Q * e.eigenvectors();
        Eigen::Index phase = -1;
        double best = .5;
        for (Eigen::Index k = 0; k < U.cols(); ++k)
            if (std::abs(U.col(k).dot(tangent)) > best)
                best = std::abs(U.col(k).dot(tangent)), phase = k;
        V step = V::Zero(N * D);
        for (Eigen::Index k = 0; k < U.cols(); ++k)
            if (k != phase)
                step += U.col(k) * (U.col(k).dot(g) / e.eigenvalues()(k));
        step *= std::min(1., 2. / step.norm());
        for (Eigen::Index j = 0; j < N; ++j)
            q[j] -= step.segment(j * D, D);
    }
    out.q = std::move(q);
    return out;
}

// Eigenvector-following trust-region search for an index-one ring: uphill
// along the lowest mode, downhill along the others, phase and rigid modes
// fixed. A trial is accepted only when the ring gradient norm decreases;
// rejected trials reuse the Hessian and cost gradients only.
Solve solveRingTrust(const Surface& s, const RingModel& r, std::vector<V> q,
                     const MassMetric& metric, double tolerance, int maximum)
{
    Solve out;
    const auto N = static_cast<Eigen::Index>(q.size());
    double radius = 2.;
    auto projected = [&](const std::vector<V>& p, const M& rigid) {
        V g = ringGradient(s, r, p);
        return V(g - rigid * (rigid.transpose() * g));
    };
    M rigid = rigidModes(q, metric);
    V g = projected(q, rigid);
    for (out.iterations = 0; out.iterations < maximum; ++out.iterations) {
        out.residual = g.norm();
        if (out.residual < tolerance) {
            out.converged = true;
            break;
        }
        const M H = ringHessian(beadHessians(s, q), r);
        Eigen::HouseholderQR<M> qr(rigid);
        const M full = qr.householderQ();
        const M Q = full.rightCols(N * D - 6);
        Eigen::SelfAdjointEigenSolver<M> e(Q.transpose() * H * Q);
        V tangent(N * D);
        for (Eigen::Index j = 0; j < N; ++j)
            tangent.segment(j * D, D) = q[(j + 1) % N] - q[(j + N - 1) % N];
        tangent.normalize();
        const M U = Q * e.eigenvectors();
        Eigen::Index phase = -1;
        double best = .5;
        for (Eigen::Index k = 0; k < U.cols(); ++k)
            if (std::abs(U.col(k).dot(tangent)) > best)
                best = std::abs(U.col(k).dot(tangent)), phase = k;
        V direction = V::Zero(N * D);
        for (Eigen::Index k = 0; k < U.cols(); ++k) {
            if (k == phase) continue;
            const double component =
                U.col(k).dot(g) / std::abs(e.eigenvalues()(k));
            direction += (k == 0 ? 1. : -1.) * component * U.col(k);
        }
        bool accepted = false;
        for (int trial = 0; trial < 12 && !accepted; ++trial) {
            const V step = direction * std::min(1., radius / direction.norm());
            std::vector<V> candidate = q;
            for (Eigen::Index j = 0; j < N; ++j)
                candidate[j] += step.segment(j * D, D);
            const M candidateRigid = rigidModes(candidate, metric);
            const V candidateGradient = projected(candidate, candidateRigid);
            if (candidateGradient.norm() < g.norm()) {
                q = std::move(candidate);
                rigid = candidateRigid;
                g = candidateGradient;
                accepted = true;
                if (step.norm() > .8 * radius)
                    radius = std::min(8., 2 * radius);
            } else {
                radius = .25 * std::min(radius, step.norm());
            }
        }
        if (!accepted) break;
    }
    out.q = std::move(q);
    return out;
}

double numerator(const Surface& s, const RingModel& r, const std::vector<V>& q,
                 const std::vector<M>& H, const MassMetric& metric,
                 Spectrum* report = nullptr, double* energy = nullptr)
{
    const Spectrum sp = spectrum(ringHessian(H, r), q, rigidModes(q, metric));
    if (report) *report = sp;
    const double U = ringEnergy(s, r, q);
    if (energy) *energy = U;
    return std::log(orbitLength(q)) + logInertia(q, metric) -
           .5 * sp.logDetPrime - r.betaN * U;
}

nlohmann::json vec(const V& v)
{
    return std::vector<double>(v.data(), v.data() + v.size());
}
}  // namespace

int main(int argc, char** argv)
{
    try {
        if (argc != 7 && argc != 8)
            throw std::invalid_argument(
                "Expected libcbe.so seed-ring.json temperature-K "
                "training-stride new-output.json gp-optimizer "
                "[reference-observations.json]");
        gpr::potentials::CbeMethaneOracle oracle(argv[1]);
        const auto seedJson = nlohmann::json::parse(std::ifstream(argv[2]));
        const double temperature = std::stod(argv[3]);
        const int stride = std::stoi(argv[4]);
        const std::string output = argv[5];
        if (std::ifstream(output))
            throw std::invalid_argument("Output must not exist");
        const double kb = 3.166811563455557e-6, amu = 1822.888486209;
        std::vector<V> physicalSeed;
        for (const auto& row: seedJson.at("positions_bohr")) {
            V x(D);
            for (Eigen::Index k = 0; k < D; ++k)
                x(k) = row.at(k).get<double>();
            physicalSeed.push_back(x);
        }
        // Optional trigonometric resampling of the periodic seed to more beads.
        if (const char* beads = std::getenv("CBE_BEADS")) {
            const auto target = static_cast<Eigen::Index>(std::stol(beads));
            const auto source = static_cast<Eigen::Index>(physicalSeed.size());
            if (target < source || target % 2 || source % 2)
                throw std::invalid_argument(
                    "Even resampled bead count no smaller than the seed "
                    "required");
            std::vector<V> resampled(target, V::Zero(D));
            for (Eigen::Index t = 0; t < target; ++t)
                for (Eigen::Index m = -source / 2; m <= source / 2; ++m) {
                    const double weight = std::abs(m) == source / 2 ? .5 : 1.;
                    for (Eigen::Index j = 0; j < source; ++j) {
                        const double angle = 2 * std::numbers::pi * m *
                                             (static_cast<double>(t) / target -
                                              static_cast<double>(j) / source);
                        resampled[t] += weight * std::cos(angle) *
                                        physicalSeed[j] /
                                        static_cast<double>(source);
                    }
                }
            physicalSeed = std::move(resampled);
        }
        const auto N = static_cast<Eigen::Index>(physicalSeed.size());
        V masses(D);
        for (int a = 0; a < 6; ++a)
            masses.segment<3>(3 * a).setConstant(amu *
                                                 (a == 1 ? 12.011 : 1.008));
        const MassMetric metric(masses, physicalSeed.front());
        // An optional fixed-random perturbation of the seed makes native
        // reoptimization expensive, to compare native call counts.
        const double seedSigma =
            std::getenv("CBE_SEED_SIGMA_BOHR")
                ? std::stod(std::getenv("CBE_SEED_SIGMA_BOHR"))
                : 0.;
        const int gpRounds = std::getenv("CBE_GP_ROUNDS")
                                 ? std::stoi(std::getenv("CBE_GP_ROUNDS"))
                                 : 1;
        if (!(seedSigma >= 0) || gpRounds < 1)
            throw std::invalid_argument(
                "Nonnegative seed perturbation and positive rounds required");
        {
            std::mt19937 generator(20261030);
            std::normal_distribution<double> normal;
            for (auto& x: physicalSeed)
                for (Eigen::Index k = 0; k < D; ++k)
                    x(k) += seedSigma * normal(generator);
        }
        std::vector<V> seed;
        for (const auto& x: physicalSeed)
            seed.push_back(metric.weighted(x));
        const RingModel ring{1 / (kb * temperature * static_cast<double>(N))};

        std::size_t nativeGradients = 0, nativeHessians = 0;
        auto nativeHessianPhysical = [&](const V& x) {
            M H(D, D);
            const double h = 5e-4;
            for (Eigen::Index k = 0; k < D; ++k) {
                V p = x, m = x;
                p(k) += h;
                m(k) -= h;
                H.col(k) = (oracle.evaluate(p).gradient -
                            oracle.evaluate(m).gradient) /
                           (2 * h);
            }
            ++nativeHessians;
            return M(.5 * (H + H.transpose()));
        };
        Surface native;
        native.energy = [&](const V& q) {
            return oracle.evaluate(metric.physical(q)).energy;
        };
        native.gradient = [&](const V& q) {
            ++nativeGradients;
            return metric.gradient(
                oracle.evaluate(metric.physical(q)).gradient);
        };
        native.hessian = [&](const V& q) {
            return metric.hessian(nativeHessianPhysical(metric.physical(q)));
        };

        const auto start = std::chrono::steady_clock::now();
        const bool trustNative =
            std::getenv("CBE_NATIVE_SOLVER") &&
            std::string(std::getenv("CBE_NATIVE_SOLVER")) == "trust";
        const Solve nativeRing =
            trustNative ? solveRingTrust(native, ring, seed, metric, 1e-9, 200)
                        : solveRing(native, ring, seed, metric, 1e-9, 60);
        const std::size_t nativeRingGradients = nativeGradients,
                          nativeRingHessians = nativeHessians;
        Spectrum nativeSpectrum;
        double nativeU = 0;
        const double Fnative = numerator(native, ring, nativeRing.q,
                                         beadHessians(native, nativeRing.q),
                                         metric, &nativeSpectrum, &nativeU);
        const double nativeSeconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          start)
                .count();
        std::cerr << "native ring converged=" << nativeRing.converged
                  << " iterations=" << nativeRing.iterations
                  << " residual=" << nativeRing.residual
                  << " negative=" << nativeSpectrum.negative
                  << " lowest=" << nativeSpectrum.lowest[0] << ","
                  << nativeSpectrum.lowest[1] << "," << nativeSpectrum.lowest[2]
                  << " F=" << Fnative << std::endl;

        gpr::AtomsConfiguration configuration;
        configuration.atoms_mov.type.resize(1, 6);
        configuration.atoms_mov.type << 0, 1, 0, 0, 0, 0;
        configuration.atoms_froz_active.type.resize(1, 0);
        configuration.atoms_froz_active.positions.resize(1, 0);
        configuration.pairtype.resize(2, 2);
        configuration.pairtype << 0, 1, 1, -1;
        configuration.n_pt = 2;
        configuration.cell[0] = configuration.cell[4] = configuration.cell[8] =
            100.;
        gpr::InputParameters parameters;
        parameters.sigma2.value = 1e-14;
        parameters.jitter_sigma2.value = 1e-14;
        parameters.magnSigma2.value = 1.;
        parameters.max_iter.value = 100;
        parameters.report_level.value = 0;
        parameters.optimization_alg.value = argv[6];
        LineIntegralGPModel model(parameters, configuration, metric);
        std::vector<V> training;
        std::vector<PotentialEvaluation> trainingValues;
        for (Eigen::Index j = 0; j < N; j += stride) {
            training.push_back(seed[j]);
            const auto value = oracle.evaluate(physicalSeed[j]);
            trainingValues.push_back(
                {value.energy, metric.gradient(value.gradient)});
        }
        const std::size_t seedTraining = training.size();
        // Native samples retained from the saddle refinement, including its
        // finite-difference Hessian displacements, as in the GPRidge protocol.
        if (argc == 8) {
            const auto reference =
                nlohmann::json::parse(std::ifstream(argv[7]));
            for (const auto& sample: reference.at("native_samples")) {
                V x(D), g(D);
                for (Eigen::Index k = 0; k < D; ++k) {
                    x(k) = sample.at("positions_bohr").at(k).get<double>();
                    g(k) = sample.at("gradient_Ha_Bohr").at(k).get<double>();
                }
                training.push_back(metric.weighted(x));
                trainingValues.push_back(
                    {sample.at("energy_Ha").get<double>(), metric.gradient(g)});
            }
        }
        model.refit(training, trainingValues);

        Surface gp;
        gp.energy = [&](const V& q) {
            return model.evaluate({q}).front().energy;
        };
        gp.gradient = [&](const V& q) {
            return model.evaluate({q}).front().gradient;
        };
        gp.hessian = [&](const V& q) {
            auto action = model.prepareHessian(q);
            if (!action)
                throw std::runtime_error("GP mean Hessian is unavailable");
            M H(D, D);
            for (Eigen::Index k = 0; k < D; ++k) {
                V column;
                if (!action(V::Unit(D, k), column))
                    throw std::runtime_error("GP mean Hessian action failed");
                H.col(k) = column;
            }
            return M(.5 * (H + H.transpose()));
        };
        Solve gpRing = solveRing(gp, ring, seed, metric, 1e-9, 60);
        // Rounds before the final batch: measure the native Newton decrement
        // at the GP beads and, while it exceeds 1e-4, add the batch and refit.
        nlohmann::json roundLog = nlohmann::json::array();
        // A round that stops reuses its native batch as the final batch.
        bool finalBatchRepeatsRound = false;
        const auto zeroThird = [](const V&, const M&) { return V::Zero(D); };
        for (int round = 1; round < gpRounds; ++round) {
            const V gfull = ringGradient(native, ring, gpRing.q);
            const std::vector<M> Hn = beadHessians(native, gpRing.q);
            rp::Ring probe;
            probe.beads = gpRing.q;
            probe.hessian = ringHessian(Hn, ring);
            probe.betaN = ring.betaN;
            probe.excludedModes = rigidModes(gpRing.q, metric);
            double decrement = std::numeric_limits<double>::infinity();
            try {
                std::vector<V> gb;
                for (Eigen::Index j = 0; j < N; ++j)
                    gb.push_back(gfull.segment(j * D, D));
                decrement = rp::secondOrderExponent(
                    rp::logRateWeights(probe, zeroThird), ring.betaN, gb);
            } catch (const std::exception& e) {
                std::cerr << "round " << round
                          << " native ring is not index one: " << e.what()
                          << std::endl;
            }
            roundLog.push_back({{"round", round},
                                {"native_newton_decrement", decrement},
                                {"native_ring_gradient_norm", gfull.norm()},
                                {"gp_ring_converged", gpRing.converged},
                                {"native_gradients_so_far", nativeGradients},
                                {"native_hessians_so_far", nativeHessians}});
            std::cerr << "round " << round << " decrement=" << decrement
                      << " gradient=" << gfull.norm() << std::endl;
            if (decrement < 1e-4) {
                finalBatchRepeatsRound = true;
                break;
            }
            std::vector<V> points = gpRing.q;
            std::vector<PotentialEvaluation> values;
            for (const auto& q: points) {
                const auto value = oracle.evaluate(metric.physical(q));
                values.push_back(
                    {value.energy, metric.gradient(value.gradient)});
            }
            model.refit(points, values);
            gpRing = solveRing(gp, ring, gpRing.q, metric, 1e-9, 60);
        }
        const std::vector<M> gpHessians = beadHessians(gp, gpRing.q);
        Spectrum gpSpectrum;
        double gpU = 0;
        const double Fgp = numerator(gp, ring, gpRing.q, gpHessians, metric,
                                     &gpSpectrum, &gpU);
        std::cerr << "gp ring converged=" << gpRing.converged
                  << " iterations=" << gpRing.iterations
                  << " residual=" << gpRing.residual
                  << " negative=" << gpSpectrum.negative
                  << " lowest=" << gpSpectrum.lowest[0] << ","
                  << gpSpectrum.lowest[1] << "," << gpSpectrum.lowest[2]
                  << " F=" << Fgp << std::endl;

        // One native batch at the GP beads.
        const std::size_t batchHessiansBefore = nativeHessians;
        std::vector<M> nativeAtGp = beadHessians(native, gpRing.q);
        V energies(N);
        std::vector<V> gradients;
        std::vector<M> curvatures;
        std::vector<V> gradientResiduals;
        double nativeEnergyAtGp = 0;
        for (Eigen::Index j = 0; j < N; ++j) {
            const auto value = oracle.evaluate(metric.physical(gpRing.q[j]));
            const auto predicted = model.evaluate({gpRing.q[j]}).front();
            energies(j) = value.energy - predicted.energy;
            gradients.push_back(metric.gradient(value.gradient) -
                                predicted.gradient);
            curvatures.push_back(nativeAtGp[j] - gpHessians[j]);
            gradientResiduals.push_back(gradients.back());
            nativeEnergyAtGp += value.energy;
        }
        const std::size_t batchHessians = nativeHessians - batchHessiansBefore;
        const double springs = gpU - [&] {
            double e = 0;
            for (const auto& q: gpRing.q)
                e += gp.energy(q);
            return e;
        }();
        const Spectrum nativeAtGpSpectrum =
            spectrum(ringHessian(nativeAtGp, ring), gpRing.q,
                     rigidModes(gpRing.q, metric));
        const double common = std::log(orbitLength(gpRing.q)) +
                              logInertia(gpRing.q, metric) -
                              .5 * nativeAtGpSpectrum.logDetPrime;
        const double Fauthor = common - ring.betaN * gpU;
        const double Freevaluated =
            common - ring.betaN * (springs + nativeEnergyAtGp);

        rp::Ring data;
        data.beads = gpRing.q;
        data.hessian = ringHessian(gpHessians, ring);
        data.betaN = ring.betaN;
        data.excludedModes = rigidModes(gpRing.q, metric);
        data.logFactorGradient = logInertiaGradient(gpRing.q, metric);
        const auto traceGradient = [&](const V& q, const M& A) {
            V g(D);
            const double h = 1e-3;
            for (Eigen::Index k = 0; k < D; ++k) {
                V p = q, m = q;
                p(k) += h;
                m(k) -= h;
                g(k) = (A.cwiseProduct(gp.hessian(p)).sum() -
                        A.cwiseProduct(gp.hessian(m)).sum()) /
                       (2 * h);
            }
            return g;
        };
        const rp::Weights w = rp::logRateWeights(data, traceGradient);
        const double correction = rp::firstOrder(
            w, rp::packChannels(energies, gradients), curvatures);
        const double curvatureOnly = rp::firstOrder(
            w, rp::packChannels(V::Zero(N), std::vector<V>(N, V::Zero(D))),
            curvatures);
        const double secondExponent =
            rp::secondOrderExponent(w, ring.betaN, gradientResiduals);
        const double Fenvelope = Fgp + correction;

        // Native-referenced orbit correction: curvature is taken exactly from
        // native Hessians at the GP beads, and the remaining first-order term
        // moves the orbit by the native Newton step through the weights built
        // from the native ring Hessian and native third derivatives.
        rp::Ring nativeData = data;
        nativeData.hessian = ringHessian(nativeAtGp, ring);
        const auto nativeTraceGradient = [&](const V& q, const M& A) {
            V g(D);
            const double h = 1e-3;
            for (Eigen::Index k = 0; k < D; ++k) {
                V p = q, m = q;
                p(k) += h;
                m(k) -= h;
                g(k) = (A.cwiseProduct(native.hessian(p)).sum() -
                        A.cwiseProduct(native.hessian(m)).sum()) /
                       (2 * h);
            }
            return g;
        };
        const std::size_t hessiansBeforeThird = nativeHessians;
        const rp::Weights wn =
            rp::logRateWeights(nativeData, nativeTraceGradient);
        const std::size_t thirdDerivativeHessians =
            nativeHessians - hessiansBeforeThird;
        // The native ring gradient at the GP beads drives the Newton step.
        std::vector<V> nativeRingGradient;
        const V fullNative = ringGradient(native, ring, gpRing.q);
        for (Eigen::Index j = 0; j < N; ++j)
            nativeRingGradient.push_back(fullNative.segment(j * D, D));
        const double orbitFirst = rp::firstOrder(
            wn, rp::packChannels(V::Zero(N), nativeRingGradient));
        const double orbitSecond =
            rp::secondOrderExponent(wn, ring.betaN, nativeRingGradient);
        const double Fnewton = Freevaluated + orbitFirst + orbitSecond;

        // The same first-order term from directional third derivatives only:
        // dq = -H^+ g, and -tr(A_j grad^3 V[dq_j])/2 is a central difference
        // of the native Hessian along the unit Newton direction of each bead.
        const std::size_t hessiansBeforeDirectional = nativeHessians;
        V gNative = fullNative;
        const V dq = -wn.pseudoInverse * gNative;
        V geometric = data.logFactorGradient;
        for (Eigen::Index j = 0; j < N; ++j) {
            const V link = gpRing.q[(j + 1) % N] - gpRing.q[j];
            const V previous = gpRing.q[j] - gpRing.q[(j + N - 1) % N];
            geometric.segment(j * D, D) +=
                (previous / previous.norm() - link / link.norm()) /
                orbitLength(gpRing.q);
        }
        double directional = geometric.dot(dq);
        for (Eigen::Index j = 0; j < N; ++j) {
            const V step = dq.segment(j * D, D);
            const double size = step.norm();
            if (!(size > 0)) continue;
            const double h = 1e-3;
            const V unit = step / size;
            const M third = (native.hessian(gpRing.q[j] + h * unit) -
                             native.hessian(gpRing.q[j] - h * unit)) /
                            (2 * h);
            directional -= .5 * size *
                           wn.pseudoInverse.block(j * D, j * D, D, D)
                               .cwiseProduct(third)
                               .sum();
        }
        const std::size_t directionalHessians =
            nativeHessians - hessiansBeforeDirectional;
        const double Fdirectional = Freevaluated + directional + orbitSecond;

        auto error = [&](double F) { return F - Fnative; };
        const std::size_t repeated =
            finalBatchRepeatsRound ? static_cast<std::size_t>(N) : 0;
        const std::size_t gpRouteHessians = nativeHessians -
                                            nativeRingHessians -
                                            thirdDerivativeHessians - repeated;
        const std::size_t gpRouteGradients =
            nativeGradients - nativeRingGradients + seedTraining - repeated;
        nlohmann::json result{
            {"temperature_K", temperature},
            {"beads", N},
            {"training_stride", stride},
            {"training_native_calls", training.size()},
            {"seed_training_calls", seedTraining},
            {"reference_training_calls", training.size() - seedTraining},
            {"gp_optimizer", argv[6]},
            {"gp_hyperparameters_converged", model.hyperparametersConverged()},
            {"native_ring",
             {{"converged", nativeRing.converged},
              {"iterations", nativeRing.iterations},
              {"residual", nativeRing.residual},
              {"negative_modes", nativeSpectrum.negative},
              {"phase_overlap", nativeSpectrum.phaseOverlap},
              {"F", Fnative},
              {"native_gradient_calls", nativeRingGradients},
              {"native_hessians", nativeRingHessians},
              {"seconds", nativeSeconds}}},
            {"gp_ring",
             {{"converged", gpRing.converged},
              {"iterations", gpRing.iterations},
              {"residual", gpRing.residual},
              {"negative_modes", gpSpectrum.negative},
              {"phase_overlap", gpSpectrum.phaseOverlap},
              {"F", Fgp},
              {"max_bead_distance_to_native",
               [&] {
                   double d = 0;
                   for (Eigen::Index j = 0; j < N; ++j)
                       d = std::max(d, (metric.physical(gpRing.q[j]) -
                                        metric.physical(nativeRing.q[j]))
                                           .norm());
                   return d;
               }()}}},
            {"native_batch_at_gp_ring",
             {{"gradient_calls", N},
              {"hessians", batchHessians},
              {"max_abs_energy_residual_Ha", energies.cwiseAbs().maxCoeff()}}},
            {"estimates_error_in_lnk",
             {{"gp_only", error(Fgp)},
              {"gp_energies_native_hessians", error(Fauthor)},
              {"native_energies_native_hessians_at_gp_ring",
               error(Freevaluated)},
              {"envelope_first_order", error(Fenvelope)},
              {"envelope_with_exponent_second_order",
               error(Fenvelope + secondExponent)},
              {"native_curvature_with_orbit_newton_correction", error(Fnewton)},
              {"native_curvature_with_directional_orbit_correction",
               error(Fdirectional)}}},
            {"native_orbit_correction",
             {{"first_order", orbitFirst},
              {"second_order_exponent", orbitSecond},
              {"third_derivative_hessians", thirdDerivativeHessians},
              {"directional_first_order", directional},
              {"directional_hessians", directionalHessians},
              {"native_ring_gradient_norm_at_gp_beads", fullNative.norm()}}},
            {"envelope",
             {{"first_order_correction", correction},
              {"curvature_part", curvatureOnly},
              {"second_order_exponent", secondExponent},
              {"phase_tangent_overlap", w.phaseTangentOverlap}}},
            {"seed_sigma_bohr", seedSigma},
            {"native_solver", trustNative ? "trust-region eigenvector following"
                                          : "clipped Newton"},
            {"gp_rounds_limit", gpRounds},
            {"rounds", roundLog},
            {"native_cost",
             {{"native_ring_gradients", nativeRingGradients},
              {"native_ring_hessians", nativeRingHessians},
              {"gp_route_gradients_including_seed_training", gpRouteGradients},
              {"gp_route_hessians_including_directional", gpRouteHessians},
              {"shared_reference_samples", training.size() - seedTraining},
              {"diagnostic_full_third_derivative_hessians",
               thirdDerivativeHessians}}},
            {"scope",
             "rate numerator at fixed temperature on the analytic CBE surface; "
             "the shared TST "
             "denominator cancels in every difference"}};
        std::ofstream(output) << result.dump(2) << "\n";
        std::cout << result.dump(2) << "\n";
        return nativeRing.converged && gpRing.converged ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << "bench_cbe_envelope_correction: " << e.what() << "\n";
        return 1;
    }
}
