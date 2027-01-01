// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_NEB_LAZYPOTENTIALORACLE_H_
#define GPR_NEB_LAZYPOTENTIALORACLE_H_

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "GPNEB.h"
#include "gpr/potentials/PotentialWrapper.h"

#ifdef GPR_HAVE_MPI
#include <mpi.h>
#endif

namespace gpr {
namespace neb {
namespace detail {

inline void computeSampleMedian(const std::vector<double>& samples,
                                double* median_out)
{
    if (!median_out || samples.empty()) return;
    std::vector<double> sorted(samples);
    std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2,
                     sorted.end());
    double median = sorted[sorted.size() / 2];
    if (sorted.size() % 2 == 0) {
        const double lo = *std::max_element(sorted.begin(),
                                            sorted.begin() + sorted.size() / 2);
        median = 0.5 * (lo + median);
    }
    *median_out = median;
}

inline void updateMedianNoiseSample(std::vector<double>& samples, double sample,
                                    double* median_out)
{
    if (!median_out || !std::isfinite(sample) || sample <= 0.0) return;
    samples.push_back(sample);
    computeSampleMedian(samples, median_out);
}

/// Collectively gather newly appended rank-local noise samples across
/// MPI_COMM_WORLD so every rank holds the exact global sample multiset and
/// computes the identical median floor at np > 1.
inline void synchronizeMedianNoiseSamples(std::vector<double>& samples,
                                          std::size_t& synced_count,
                                          double* median_out)
{
    if (!median_out) return;
    if (synced_count > samples.size()) synced_count = samples.size();
#ifdef GPR_HAVE_MPI
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        int mpi_down = 0;
        MPI_Finalized(&mpi_down);
        if (!mpi_down) {
            int nprocs = 1;
            MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
            if (nprocs > 1) {
                const int local_new =
                    static_cast<int>(samples.size() - synced_count);
                std::vector<int> counts(static_cast<std::size_t>(nprocs), 0);
                MPI_Allgather(&local_new, 1, MPI_INT, counts.data(), 1, MPI_INT,
                              MPI_COMM_WORLD);
                std::vector<int> displs(static_cast<std::size_t>(nprocs), 0);
                int total_new = 0;
                for (int r = 0; r < nprocs; ++r) {
                    displs[static_cast<std::size_t>(r)] = total_new;
                    total_new += counts[static_cast<std::size_t>(r)];
                }
                if (total_new > 0) {
                    std::vector<double> gathered(
                        static_cast<std::size_t>(total_new), 0.0);
                    const double* sendbuf =
                        local_new > 0 ? (samples.data() + synced_count)
                                      : nullptr;
                    MPI_Allgatherv(sendbuf, local_new, MPI_DOUBLE,
                                   gathered.data(), counts.data(),
                                   displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
                    samples.resize(synced_count);
                    samples.insert(samples.end(), gathered.begin(),
                                   gathered.end());
                    synced_count = samples.size();
                    computeSampleMedian(samples, median_out);
                }
                return;
            }
        }
    }
#endif
    synced_count = samples.size();
    computeSampleMedian(samples, median_out);
}

/// The potential behind a run's oracle, built on first use, and the
/// accounting every oracle call shares: the call counter, the oracle
/// wall and the running noise medians. The single-point oracle and the
/// whole-batch oracle of one run are two views of one state, so a point
/// measured through either is counted, timed and sampled the same way.
struct LazyPotentialOracleState {
    LazyPotentialOracleState(
        std::function<pot::PotentialWrapper()> factory_in,
        std::vector<int> atomic_numbers_in, std::array<double, 9> box_in,
        int& oracle_call_counter_in, double* oracle_seconds_in = nullptr,
        double* oracle_energy_noise_rms_in = nullptr,
        const bool* oracle_variance_updates_enabled_in = nullptr,
        double* oracle_force_noise_rms_in = nullptr,
        std::shared_ptr<const gpr::WallClockLimit> wall_clock_limit_in =
            nullptr)
        : factory(std::move(factory_in)),
          atomic_numbers(std::move(atomic_numbers_in)),
          box(box_in),
          oracle_call_counter(oracle_call_counter_in),
          oracle_seconds(oracle_seconds_in),
          oracle_energy_noise_rms(oracle_energy_noise_rms_in),
          oracle_variance_updates_enabled(oracle_variance_updates_enabled_in),
          oracle_force_noise_rms(oracle_force_noise_rms_in),
          wall_clock_limit(std::move(wall_clock_limit_in))
    {
        if (!factory) {
            throw std::invalid_argument(
                "lazy potential oracle requires a potential factory");
        }
    }

    std::function<pot::PotentialWrapper()> factory;
    std::unique_ptr<pot::PotentialWrapper> potential;
    std::vector<int> atomic_numbers;
    std::array<double, 9> box{};
    int& oracle_call_counter;
    double* oracle_seconds = nullptr;
    double* oracle_energy_noise_rms = nullptr;
    const bool* oracle_variance_updates_enabled = nullptr;
    double* oracle_force_noise_rms = nullptr;
    std::shared_ptr<const gpr::WallClockLimit> wall_clock_limit;
    std::vector<double> energy_noise_samples;
    std::vector<double> force_noise_samples;
    std::size_t synced_energy_noise_count = 0;
    std::size_t synced_force_noise_count = 0;

    /// Collectively synchronize noise samples across all MPI ranks so every
    /// rank sees the identical global median energy and force noise floors.
    void synchronizeNoiseMedians()
    {
        synchronizeMedianNoiseSamples(energy_noise_samples,
                                      synced_energy_noise_count,
                                      oracle_energy_noise_rms);
        synchronizeMedianNoiseSamples(force_noise_samples,
                                      synced_force_noise_count,
                                      oracle_force_noise_rms);
    }

    pot::PotentialWrapper& wrapped()
    {
        gpr::requireWallClock(wall_clock_limit);
        if (!potential) {
            potential = std::make_unique<pot::PotentialWrapper>(factory());
        }
        return *potential;
    }

    /// Energy and gradient (dE/dR, the negated force) of every point,
    /// in one call when the batch surface carries both noise channels
    /// and the batch holds more than one point, point by point otherwise.
    /// Each attempted point counts as one oracle call; a single point is
    /// the same potential call as through the single surface.
    std::vector<std::pair<double, Eigen::VectorXd>> evaluate(
        const std::vector<Eigen::VectorXd>& points)
    {
        const long n_atoms = static_cast<long>(atomic_numbers.size());
        const std::size_t B = points.size();
        std::vector<std::pair<double, Eigen::VectorXd>> out(B);
        if (B == 0) return out;
        gpr::requireWallClock(wall_clock_limit);
        for (const Eigen::VectorXd& point: points) {
            if (point.size() != 3 * n_atoms) {
                throw std::runtime_error(
                    "oracle: positions size mismatch with atom count");
            }
        }
        pot::PotentialWrapper& wrapper = wrapped();
        const auto stride = static_cast<std::size_t>(3 * n_atoms);
        std::vector<double> energy_noise(B, 0.0);
        std::vector<double> force_noise(B, 0.0);
        struct OracleTimer {
            double* seconds;
            std::chrono::steady_clock::time_point start =
                std::chrono::steady_clock::now();
            ~OracleTimer()
            {
                if (seconds) {
                    *seconds += std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - start)
                                    .count();
                }
            }
        } timer{oracle_seconds};
        // Adds the change of the process count over its lifetime to the
        // caller's counter, on a return and on an exception alike: a point
        // the potential refused was still attempted.
        struct CountedCalls {
            int& counter;
            long before = pot::oracleEvaluations();
            ~CountedCalls()
            {
                counter += static_cast<int>(pot::oracleEvaluations() - before);
            }
        };
        if (B > 1 && wrapper.hasForceBatchWithUncertainty()) {
            std::vector<double> R(B * stride);
            std::vector<double> F(R.size(), 0.0);
            std::vector<double> U(B, 0.0);
            for (std::size_t b = 0; b < B; ++b) {
                std::copy(points[b].data(), points[b].data() + stride,
                          R.data() + b * stride);
            }
            // A native batch cannot report which points it attempted on
            // failure, so the submitted group counts in full. The count
            // itself lives on the potential, for the whole run.
            gpr::requireWallClock(wall_clock_limit);
            {
                const CountedCalls counted{oracle_call_counter};
                wrapper.forceBatchWithUncertainty(
                    n_atoms, B, R.data(), atomic_numbers.data(), F.data(),
                    U.data(), energy_noise.data(), force_noise.data(),
                    box.data());
            }
            for (std::size_t b = 0; b < B; ++b) {
                out[b].first = U[b];
                out[b].second = -Eigen::Map<const Eigen::VectorXd>(
                    F.data() + b * stride, 3 * n_atoms);
            }
        } else {
            for (std::size_t b = 0; b < B; ++b) {
                gpr::requireWallClock(wall_clock_limit);
                Eigen::VectorXd forces =
                    Eigen::VectorXd::Zero(points[b].size());
                double energy = 0.0;
                {
                    const CountedCalls counted{oracle_call_counter};
                    wrapper.forceWithUncertainty(
                        n_atoms, points[b].data(), atomic_numbers.data(),
                        forces.data(), &energy, &energy_noise[b],
                        &force_noise[b], box.data());
                }
                out[b] = {energy, -forces};
            }
        }
        const bool record_variance = !oracle_variance_updates_enabled ||
                                     *oracle_variance_updates_enabled;
        if (record_variance) {
            // Median, not mean: the model-noise floor should describe the
            // majority region the surrogate actually works in. A minority
            // of wall-region calls carries eV-scale model uncertainty
            // (repulsive geometries on the initial interpolated band), and
            // a running mean lets that heavy tail set the floor for the
            // whole run -- the saddle-region data, where the model is
            // confident to ~1e-3 eV, then swims in a fake noise bath and
            // the likelihood smooths the fit flat.
            for (std::size_t b = 0; b < B; ++b) {
                updateMedianNoiseSample(energy_noise_samples, energy_noise[b],
                                        oracle_energy_noise_rms);
                updateMedianNoiseSample(force_noise_samples, force_noise[b],
                                        oracle_force_noise_rms);
            }
        }
        return out;
    }

    /// True when the wrapped potential exposes an analytic HVP surface.
    [[nodiscard]] bool hasHvp()
    {
        return wrapped().hasHvp();
    }

    /// Exact energy Hessian-vector product H(positions) * direction,
    /// counted and timed identically to force evaluations. Returns an empty
    /// vector when the wrapped potential has no analytic HVP surface.
    Eigen::VectorXd evaluateHvp(const Eigen::VectorXd& positions,
                                const Eigen::VectorXd& direction)
    {
        const long n_atoms = static_cast<long>(atomic_numbers.size());
        if (positions.size() != 3 * n_atoms ||
            direction.size() != 3 * n_atoms) {
            throw std::runtime_error(
                "oracle: HVP vector size mismatch with atom count");
        }
        gpr::requireWallClock(wall_clock_limit);
        pot::PotentialWrapper& wrapper = wrapped();
        if (!wrapper.hasHvp()) return {};
        struct OracleTimer {
            double* seconds;
            std::chrono::steady_clock::time_point start =
                std::chrono::steady_clock::now();
            ~OracleTimer()
            {
                if (seconds) {
                    *seconds += std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - start)
                                    .count();
                }
            }
        } timer{oracle_seconds};
        struct CountedCalls {
            int& counter;
            long before = pot::oracleEvaluations();
            ~CountedCalls()
            {
                counter += static_cast<int>(pot::oracleEvaluations() - before);
            }
        };
        Eigen::VectorXd hv = Eigen::VectorXd::Zero(positions.size());
        {
            const CountedCalls counted{oracle_call_counter};
            wrapper.hvp(n_atoms, positions.data(), atomic_numbers.data(),
                        direction.data(), hv.data(), box.data());
        }
        return hv;
    }
};

}  // namespace detail

/// The single-point oracle of a run. The potential is built on the first
/// call; @p state_out receives the shared state so that the whole-batch
/// oracle of the same run (makeLazyPotentialBatchOracle) measures through
/// the same instance and the same accounting.
inline NEBOracle makeLazyPotentialOracle(
    std::function<pot::PotentialWrapper()> potential_factory,
    std::vector<int> atomic_numbers, std::array<double, 9> box,
    int& oracle_call_counter, double* oracle_seconds = nullptr,
    double* oracle_energy_noise_rms = nullptr,
    const bool* oracle_variance_updates_enabled = nullptr,
    double* oracle_force_noise_rms = nullptr,
    std::shared_ptr<detail::LazyPotentialOracleState>* state_out = nullptr,
    std::shared_ptr<const gpr::WallClockLimit> wall_clock_limit = nullptr)
{
    auto state = std::make_shared<detail::LazyPotentialOracleState>(
        std::move(potential_factory), std::move(atomic_numbers), box,
        oracle_call_counter, oracle_seconds, oracle_energy_noise_rms,
        oracle_variance_updates_enabled, oracle_force_noise_rms,
        std::move(wall_clock_limit));
    if (state_out) *state_out = state;
    return [state](const Eigen::VectorXd& positions)
               -> std::pair<double, Eigen::VectorXd> {
        return state->evaluate({positions}).front();
    };
}

/// Whole-batch companion to ~makeLazyPotentialOracle~ over the same
/// state: one potential call per batch when the wrapped source has a
/// batch surface (a UMA band package runs one graph call per chunk),
/// a per-point walk through the same wrapper otherwise.
inline NEBBatchOracle makeLazyPotentialBatchOracle(
    std::shared_ptr<detail::LazyPotentialOracleState> state)
{
    if (!state) {
        throw std::invalid_argument(
            "lazy potential batch oracle requires the single oracle's state");
    }
    return
        [state = std::move(state)](const std::vector<Eigen::VectorXd>& points)
            -> std::vector<std::pair<double, Eigen::VectorXd>> {
            return state->evaluate(points);
        };
}

/// Collective MPI noise-floor sync callback for
/// ~GPNEBConfig::oracle_noise_sync~.
inline std::function<void()> makeLazyPotentialNoiseSync(
    std::shared_ptr<detail::LazyPotentialOracleState> state)
{
    if (!state) return {};
    return [state = std::move(state)]() { state->synchronizeNoiseMedians(); };
}

/// Analytic Hessian-vector product companion to ~makeLazyPotentialOracle~
/// over the same state and accounting.
inline NEBHvpOracle makeLazyPotentialHvpOracle(
    std::shared_ptr<detail::LazyPotentialOracleState> state)
{
    if (!state) return {};
    return [state = std::move(state)](
               const Eigen::VectorXd& positions,
               const Eigen::VectorXd& direction) -> Eigen::VectorXd {
        return state->evaluateHvp(positions, direction);
    };
}

/// Capability query for ~GPNEBConfig::has_hvp_oracle~ over the same lazy state.
inline std::function<bool()> makeLazyPotentialHasHvp(
    std::shared_ptr<detail::LazyPotentialOracleState> state)
{
    if (!state) return {};
    return [state = std::move(state)]() { return state->hasHvp(); };
}

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_LAZYPOTENTIALORACLE_H_
