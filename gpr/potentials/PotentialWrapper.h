// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

//
//  PotentialWrapper.h
//  gpr_dimer
//
//  Type-erased wrapper for potential energy surfaces.
//

#ifndef PotentialWrapper_h
#define PotentialWrapper_h

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "rgpot/ForceStructs.hpp"
#include "rgpot/types/AtomMatrix.hpp"

namespace rgpot {
class PotentialBase;
}

namespace pot {

class ActiveGPPotential;

/// Negative energy variances at least this large, relative to 1 eV^2, are
/// cancellation between the prior diagonal and the solved quadratic form.
/// They are clamped to zero. A more negative value is an error.
inline constexpr double kEnergyVarianceNegativeRtol = 1.0e-8;

/// True when a raw energy variance may be kept.
///
/// A non-finite value, or one below -kEnergyVarianceNegativeRtol, is
/// rejected. A value in [-kEnergyVarianceNegativeRtol, 0) is cancellation
/// and may stay negative on a raw-variance slot.
inline bool energyVarianceAccepted(const double variance) noexcept
{
    return std::isfinite(variance) && variance >= -kEnergyVarianceNegativeRtol;
}

/// Convert rgpot's energy-variance slot to the wrapper's RMS contract.
///
/// A variance energyVarianceAccepted rejects is reported to the caller.
/// A smaller negative value is clamped to zero before the square root.
inline double energyVarianceToRms(const double variance)
{
    if (!energyVarianceAccepted(variance))
        throw std::domain_error(
            "PotentialWrapper: rgpot energy variance must be finite and "
            "non-negative");
    if (variance < 0.0) return 0.0;
    return std::sqrt(variance);
}

/// One count of oracle evaluations for the whole process. It is not a
/// variable of any search loop: every potential evaluation, including
/// stencils, refinement probes and escape-path stencils, adds to it.
/// Nested wrappers count the outermost evaluation once.
void resetOracleEvaluations() noexcept;
[[nodiscard]] long oracleEvaluations() noexcept;
void pushOracleEvaluations(long evaluations) noexcept;
void popOracleEvaluations() noexcept;

struct OracleEvaluationScope {
    explicit OracleEvaluationScope(long evaluations)
    {
        pushOracleEvaluations(evaluations);
    }
    ~OracleEvaluationScope()
    {
        popOracleEvaluations();
    }
    OracleEvaluationScope(const OracleEvaluationScope&) = delete;
    OracleEvaluationScope& operator=(const OracleEvaluationScope&) = delete;
};

/**
 * @brief Type-erased wrapper around any potential that provides a force()
 * interface.
 *
 * Accepts a std::function with the legacy EON force() signature, allowing
 * any potential (EAM, Morse, rgpot, RPC, lambda) to be used without
 * templates.
 */
class PotentialWrapper {
    struct RichForceTag { };

public:
    /// The legacy force signature. The slot before the cell is the
    /// energy-noise RMS, a standard deviation in eV and not a variance; it
    /// is forwarded as the energy_noise_rms of ForceWithUncertaintyFn and
    /// there is no force-noise slot.
    using ForceFn = std::function<void(
        long N, const double* R, const int* atomicNrs, double* F, double* U,
        double* energy_noise_rms, const double* box)>;
    using ForceWithUncertaintyFn = std::function<void(
        long N, const double* R, const int* atomicNrs, double* F, double* U,
        double* energy_noise_rms, double* force_noise_rms, const double* box)>;
    /// Batched means: B same-composition systems, B * 3N coordinates
    /// and forces, B energies, and one shared box.
    using ForceBatchFn = std::function<void(
        long N, std::size_t B, const double* R, const int* atomicNrs, double* F,
        double* U, const double* box)>;
    /// A batch with force noise and zero energy noise.
    using ForceBatchWithForceNoiseFn = std::function<void(
        long N, std::size_t B, const double* R, const int* atomicNrs, double* F,
        double* U, double* V, const double* box)>;
    /// Both optional noise arrays use the single-call RMS conventions.
    using ForceBatchWithUncertaintyFn = std::function<void(
        long N, std::size_t B, const double* R, const int* atomicNrs, double* F,
        double* U, double* energy_noise_rms, double* force_noise_rms,
        const double* box)>;
    /// Analytic energy Hessian-vector product H(R) * direction, in eV/A
    /// for a direction in A. direction and hv_out hold 3*N doubles and
    /// must not overlap.
    using HvpFn = std::function<void(
        long N, const double* R, const int* atomicNrs, const double* direction,
        double* hv_out, const double* box)>;

    explicit PotentialWrapper(ForceFn fn)
    {
        if (!fn) {
            throw std::invalid_argument(
                "PotentialWrapper: force function must not be null");
        }
        m_force_with_uncertainty =
            [fn = std::move(fn)](long N, const double* R, const int* atomicNrs,
                                 double* F, double* U, double* energy_noise_rms,
                                 double* force_noise_rms,
                                 const double* box) mutable {
                fn(N, R, atomicNrs, F, U, energy_noise_rms, box);
                // This adapter has no force-noise channel. Publish the
                // zero only after fn returns, so a throw leaves the
                // caller buffer untouched.
                if (force_noise_rms) *force_noise_rms = 0.0;
            };
    }

    /**
     * @brief Invoke the wrapped potential.
     */
    void force(long N, const double* R, const int* atomicNrs, double* F,
               double* U, double* energy_noise_rms, const double* box)
    {
        forceWithUncertainty(N, R, atomicNrs, F, U, energy_noise_rms, nullptr,
                             box);
    }

    void forceWithUncertainty(long N, const double* R, const int* atomicNrs,
                              double* F, double* U, double* energy_noise_rms,
                              double* force_noise_rms, const double* box)
    {
        const OracleEvaluationScope scope(1);
        m_force_with_uncertainty(N, R, atomicNrs, F, U, energy_noise_rms,
                                 force_noise_rms, box);
    }

    static PotentialWrapper from_force_with_uncertainty(
        ForceWithUncertaintyFn fn)
    {
        return PotentialWrapper(std::move(fn), RichForceTag{});
    }

    /// True when the wrapped source can evaluate a same-composition
    /// batch in one call (rgpot forceBatch surface).
    [[nodiscard]] bool hasForceBatch() const noexcept
    {
        return static_cast<bool>(m_force_batch) ||
               hasForceBatchWithUncertainty();
    }

    [[nodiscard]] bool hasForceBatchWithUncertainty() const noexcept
    {
        return static_cast<bool>(m_force_batch_with_uncertainty);
    }

    /// True when the wrapped source exposes an analytic Hessian-vector
    /// product surface (e.g. rgpot_engine_hvp with analytic_hvp != 0).
    [[nodiscard]] bool hasHvp() const noexcept
    {
        return static_cast<bool>(m_hvp);
    }

    void setHvp(HvpFn fn)
    {
        m_hvp = std::move(fn);
    }

    void setHvp(std::nullptr_t)
    {
        m_hvp = {};
    }

    /// Evaluate the analytic energy Hessian-vector product H(R) * direction.
    /// Requires hasHvp(). Counts as one oracle evaluation.
    void hvp(long N, const double* R, const int* atomicNrs,
             const double* direction, double* hv_out, const double* box)
    {
        if (!m_hvp) {
            throw std::logic_error(
                "PotentialWrapper: no analytic HVP surface on this potential");
        }
        if (N <= 0 || R == nullptr || atomicNrs == nullptr ||
            direction == nullptr || hv_out == nullptr) {
            throw std::invalid_argument(
                "PotentialWrapper: invalid analytic HVP arguments");
        }
        const OracleEvaluationScope scope(1);
        m_hvp(N, R, atomicNrs, direction, hv_out, box);
    }

    void setForceBatch(ForceBatchFn fn)
    {
        m_force_batch = std::move(fn);
        m_force_batch_with_uncertainty = {};
    }

    void setForceBatch(std::nullptr_t)
    {
        setForceBatch(ForceBatchFn{});
    }

    void setForceBatch(ForceBatchWithForceNoiseFn fn)
    {
        if (!fn) {
            setForceBatchWithUncertainty({});
            return;
        }
        setForceBatchWithUncertainty(
            [fn = std::move(fn)](long N, std::size_t B, const double* R,
                                 const int* atomicNrs, double* F, double* U,
                                 double* energy_noise, double* force_noise,
                                 const double* box) {
                fn(N, B, R, atomicNrs, F, U, force_noise, box);
                // This adapter has no energy-noise channel. Zero it only
                // after the batch returns so a throw leaves the caller
                // buffer untouched.
                if (energy_noise) std::fill_n(energy_noise, B, 0.0);
            });
    }

    void setForceBatchWithUncertainty(ForceBatchWithUncertaintyFn fn)
    {
        m_force_batch_with_uncertainty = std::move(fn);
        m_force_batch = {};
    }

    /// Batched means; requires hasForceBatch().
    void forceBatch(long N, std::size_t B, const double* R,
                    const int* atomicNrs, double* F, double* U,
                    const double* box)
    {
        const OracleEvaluationScope scope(static_cast<long>(B));
        if (m_force_batch_with_uncertainty) {
            m_force_batch_with_uncertainty(N, B, R, atomicNrs, F, U, nullptr,
                                           nullptr, box);
        } else if (m_force_batch) {
            m_force_batch(N, B, R, atomicNrs, F, U, box);
        } else {
            throw std::logic_error(
                "PotentialWrapper: no batch surface on this potential");
        }
    }

    /// Batched evaluation with optional force noise.
    void forceBatch(long N, std::size_t B, const double* R,
                    const int* atomicNrs, double* F, double* U, double* V,
                    const double* box)
    {
        if (!V) {
            forceBatch(N, B, R, atomicNrs, F, U, box);
            return;
        }
        forceBatchWithUncertainty(N, B, R, atomicNrs, F, U, nullptr, V, box);
    }

    /// Preserve both noise channels, using single calls if the batch
    /// surface provides only means.
    void forceBatchWithUncertainty(long N, std::size_t B, const double* R,
                                   const int* atomicNrs, double* F, double* U,
                                   double* energy_noise, double* force_noise,
                                   const double* box)
    {
        const OracleEvaluationScope scope(static_cast<long>(B));
        if (m_force_batch_with_uncertainty) {
            m_force_batch_with_uncertainty(N, B, R, atomicNrs, F, U,
                                           energy_noise, force_noise, box);
            return;
        }
        // No uncertainty batch: each image is its own call. Hold every
        // image until the last call returns, so a failed check on a
        // later image leaves the caller buffers untouched. A negative
        // count casts 3*N to a huge size_t; reject it before any image
        // is evaluated, as the native batch does.
        if (N <= 0) {
            throw std::invalid_argument(
                "PotentialWrapper: n_atoms must be positive");
        }
        const auto stride = static_cast<std::size_t>(N) * 3;
        const bool write_forces = F != nullptr && stride > 0;
        const bool write_energy = U != nullptr;
        const bool write_energy_noise = energy_noise != nullptr;
        const bool write_force_noise = force_noise != nullptr;
        std::vector<double> scratch_forces(write_forces ? B * stride : 0);
        std::vector<double> scratch_energy(write_energy ? B : 0);
        std::vector<double> scratch_energy_noise(write_energy_noise ? B : 0);
        std::vector<double> scratch_force_noise(write_force_noise ? B : 0);
        for (std::size_t b = 0; b < B; ++b) {
            forceWithUncertainty(
                N, R + b * stride, atomicNrs,
                write_forces ? scratch_forces.data() + b * stride : nullptr,
                write_energy ? scratch_energy.data() + b : nullptr,
                write_energy_noise ? scratch_energy_noise.data() + b : nullptr,
                write_force_noise ? scratch_force_noise.data() + b : nullptr,
                box);
        }
        if (write_forces && B > 0)
            std::copy_n(scratch_forces.data(), scratch_forces.size(), F);
        if (write_energy && B > 0) std::copy_n(scratch_energy.data(), B, U);
        if (write_energy_noise && B > 0)
            std::copy_n(scratch_energy_noise.data(), B, energy_noise);
        if (write_force_noise && B > 0)
            std::copy_n(scratch_force_noise.data(), B, force_noise);
    }

    /**
     * @brief Compose geometry output with an independent energy-uncertainty
     * source.
     *
     * Energy, forces, and force noise come from @p geometry. Energy noise
     * is published from the second potential only after that call returns.
     * The second potential is evaluated only when energy noise is requested;
     * its energy and forces are discarded.
     */
    static PotentialWrapper composeGeometryAndEnergyUncertainty(
        PotentialWrapper geometry, PotentialWrapper uncertainty)
    {
        auto hvp_fn = geometry.m_hvp;
        auto composed = from_force_with_uncertainty(
            [geometry = std::move(geometry),
             uncertainty = std::move(uncertainty)](
                long N, const double* R, const int* atomicNrs, double* F,
                double* U, double* energy_noise_rms, double* force_noise_rms,
                const double* box) mutable {
                // Geometry may report its own energy noise. Keep that off
                // the caller pointer until the uncertainty source accepts
                // its variance; a throw there must leave this channel.
                double geometry_energy_noise = 0.0;
                geometry.forceWithUncertainty(N, R, atomicNrs, F, U,
                                              energy_noise_rms != nullptr
                                                  ? &geometry_energy_noise
                                                  : nullptr,
                                              force_noise_rms, box);
                if (!energy_noise_rms) return;

                const std::size_t n_components =
                    N > 0 ? static_cast<std::size_t>(N) * 3 : 0;
                std::vector<double> discarded_forces(n_components);
                double discarded_energy = 0.0;
                double source_energy_noise_rms = 0.0;
                double discarded_force_noise_rms = 0.0;
                uncertainty.forceWithUncertainty(
                    N, R, atomicNrs, discarded_forces.data(), &discarded_energy,
                    &source_energy_noise_rms, &discarded_force_noise_rms, box);
                *energy_noise_rms = source_energy_noise_rms;
            });
        if (hvp_fn) composed.setHvp(std::move(hvp_fn));
        return composed;
    }

    /**
     * @brief Route a legacy scalar uncertainty into the force-noise channel.
     *
     * This adapts sources whose three-value interface reports a force-scale
     * diagnostic through the legacy energy-uncertainty slot.
     */
    static PotentialWrapper routeEnergyUncertaintyToForceChannel(
        PotentialWrapper source)
    {
        auto hvp_fn = source.m_hvp;
        auto routed = from_force_with_uncertainty(
            [source = std::move(source)](
                long N, const double* R, const int* atomicNrs, double* F,
                double* U, double* energy_noise_rms, double* force_noise_rms,
                const double* box) mutable {
                double routed_force_noise_rms = 0.0;
                double discarded_force_noise_rms = 0.0;
                source.forceWithUncertainty(N, R, atomicNrs, F, U,
                                            &routed_force_noise_rms,
                                            &discarded_force_noise_rms, box);
                if (energy_noise_rms) *energy_noise_rms = 0.0;
                if (force_noise_rms) *force_noise_rms = routed_force_noise_rms;
            });
        if (hvp_fn) routed.setHvp(std::move(hvp_fn));
        return routed;
    }

    /**
     * @brief Factory: adapt an rgpot PotentialBase subclass.
     *
     * Bridges rgpot's operator()(AtomMatrix, vector<int>, box) -> (energy,
     * AtomMatrix) to the legacy force() signature.
     */
    template <typename RgPot>
    static PotentialWrapper from_rgpot(RgPot& pot)
    {
        // ActiveGPPotential publishes a standard deviation. dynamic_cast
        // to that type needs a complete type, and ActiveGPPotential.h
        // includes rgmin.h, which an installed prefix does not ship.
        // The out-of-line shared_ptr overload already squares a positive
        // active-GP slot where the type is complete. A no-op deleter
        // keeps the caller's lifetime. That overload also installs the
        // erased batch.
        if constexpr (std::is_same_v<std::remove_cv_t<RgPot>,
                                     rgpot::PotentialBase>) {
            std::shared_ptr<rgpot::PotentialBase> alias(
                &pot, [](rgpot::PotentialBase*) {});
            return from_rgpot(std::move(alias));
        } else {
            return from_rgpot_caller(
                [&pot](const rgpot::types::AtomMatrix& positions,
                       const std::vector<int>& atmtypes,
                       const std::array<std::array<double, 3>, 3>& cell) {
                    // ActiveGPPotential::operator() returns the posterior
                    // energy standard deviation. Square a positive value so
                    // the one root below restores it.
                    auto result = pot(positions, atmtypes, cell);
                    if constexpr (std::is_same_v<std::remove_cv_t<RgPot>,
                                                 ActiveGPPotential>) {
                        auto& slot = std::get<2>(result);
                        if (slot > 0.0) slot *= slot;
                    }
                    return result;
                });
        }
    }

    /**
     * @brief Factory: adapt and own an rgpot PotentialBase subclass.
     *
     * Use this when the wrapper outlives the local scope that creates the
     * rgpot instance.
     */
    template <typename RgPot>
    static PotentialWrapper from_rgpot(std::shared_ptr<RgPot> pot)
    {
        if (!pot) {
            throw std::invalid_argument(
                "PotentialWrapper: rgpot shared pointer must not be null");
        }
        auto wrapper = from_rgpot_caller(
            [pot](const rgpot::types::AtomMatrix& positions,
                  const std::vector<int>& atmtypes,
                  const std::array<std::array<double, 3>, 3>& cell) {
                auto result = (*pot)(positions, atmtypes, cell);
                if constexpr (std::is_same_v<std::remove_cv_t<RgPot>,
                                             ActiveGPPotential>) {
                    auto& slot = std::get<2>(result);
                    if (slot > 0.0) slot *= slot;
                }
                return result;
            });
        // Batch surface. An rgpot CRTP potential carries forceBatch (a
        // per-system fallback in the base, a one-call kernel where the
        // backend implements forceBatchImpl, e.g. the UMA band graph).
        // Not everything reaching this template is one: the Python
        // trampoline is a plain callable with the operator() signature
        // and nothing else, so the member is checked rather than assumed.
        if constexpr (requires(RgPot& p, rgpot::ForceBatch& b) {
                          p.forceBatch(b);
                      }) {
            using Result = std::invoke_result_t<
                RgPot&, const rgpot::types::AtomMatrix&,
                const std::vector<int>&,
                const std::array<std::array<double, 3>, 3>&>;
            constexpr auto arity = std::tuple_size<std::decay_t<Result>>::value;
            ForceBatchWithUncertaintyFn native_batch =
                [pot = std::move(pot)](long N, std::size_t B, const double* R,
                                       const int* atomicNrs, double* F,
                                       double* U, double* energy_noise,
                                       double* force_noise, const double* box) {
                    // A non-positive count would hand the caller force
                    // pointer to the backend, and a negative count casts
                    // to a huge size_t. Reject it before any call.
                    if (N <= 0) {
                        throw std::invalid_argument(
                            "PotentialWrapper: n_atoms must be positive");
                    }
                    // ForceInput carries const members: build in place.
                    // rgpot writes forces through ForceOut::F. Keep forces,
                    // energies, and both noise channels in scratch until
                    // every system's variance validates.
                    const std::size_t stride = static_cast<std::size_t>(N) * 3;
                    std::vector<double> scratch_forces(B * stride);
                    std::vector<rgpot::ForceInput> in;
                    std::vector<rgpot::ForceOut> out;
                    in.reserve(B);
                    out.reserve(B);
                    for (std::size_t b = 0; b < B; ++b) {
                        in.push_back(
                            rgpot::ForceInput{static_cast<std::size_t>(N),
                                              R + b * 3 * N, atomicNrs, box});
                        out.emplace_back();
                        out.back().F = scratch_forces.data() + b * stride;
                    }
                    rgpot::ForceBatch batch{B, in.data(), out.data()};
                    pot->forceBatch(batch);
                    std::vector<double> energy_rms;
                    if (energy_noise != nullptr) {
                        energy_rms.resize(B);
                        for (std::size_t b = 0; b < B; ++b) {
                            if constexpr (arity >= 3) {
                                double slot = out[b].variance;
                                if constexpr (std::is_same_v<
                                                  std::remove_cv_t<RgPot>,
                                                  ActiveGPPotential>) {
                                    if (slot > 0.0) slot *= slot;
                                }
                                energy_rms[b] = energyVarianceToRms(slot);
                            } else
                                energy_rms[b] = 0.0;
                        }
                    }
                    if (F != nullptr) {
                        std::copy_n(scratch_forces.data(),
                                    scratch_forces.size(), F);
                    }
                    // A null energy pointer is left untouched, as the
                    // means-only fallback does.
                    if (U != nullptr) {
                        for (std::size_t b = 0; b < B; ++b)
                            U[b] = out[b].energy;
                    }
                    if (energy_noise != nullptr)
                        std::copy_n(energy_rms.data(), B, energy_noise);
                    if (force_noise != nullptr)
                        std::fill_n(force_noise, B, 0.0);
                };
            if constexpr (arity <= 3) {
                // rgpot's third tuple value is ForceOut::variance, which
                // the single-call adapter carries as energy noise.
                wrapper.setForceBatchWithUncertainty(std::move(native_batch));
            } else {
                // One variance slot cannot represent two noise channels.
                wrapper.setForceBatch([native_batch = std::move(native_batch)](
                                          long N, std::size_t B,
                                          const double* R, const int* atomicNrs,
                                          double* F, double* U,
                                          const double* box) {
                    native_batch(N, B, R, atomicNrs, F, U, nullptr, nullptr,
                                 box);
                });
            }
        } else {
            // Walk the systems so the surface still answers. Leaving it
            // unset would be legal -- hasForceBatch() models absence --
            // but it would silently drop band batching for every
            // Python-defined potential, and the caller wants the answer
            // rather than a promise about how many calls produced it.
            wrapper.m_force_batch = [pot = std::move(pot)](
                                        long N, std::size_t B, const double* R,
                                        const int* atomicNrs, double* F,
                                        double* U, const double* box) {
                // A negative count casts to a huge size_t and builds a
                // bogus type range. Reject it before any call, as the
                // native batch does.
                if (N <= 0) {
                    throw std::invalid_argument(
                        "PotentialWrapper: n_atoms must be positive");
                }
                const auto n = static_cast<std::size_t>(N);
                std::array<std::array<double, 3>, 3> cell{};
                if (box != nullptr) {
                    for (std::size_t r = 0; r < 3; ++r)
                        for (std::size_t c = 0; c < 3; ++c)
                            cell[r][c] = box[r * 3 + c];
                }
                if (atomicNrs == nullptr || (B > 0 && R == nullptr)) {
                    throw std::invalid_argument(
                        "PotentialWrapper: n_atoms must be positive");
                }
                const std::vector<int> types(atomicNrs, atomicNrs + n);
                // Compute every image before writing. A throw on a later
                // image must leave the caller buffers untouched.
                const std::size_t stride = 3 * n;
                std::vector<double> scratch_energies(B);
                std::vector<double> scratch_forces(B * stride);
                for (std::size_t b = 0; b < B; ++b) {
                    rgpot::types::AtomMatrix pos(n, 3);
                    for (std::size_t a = 0; a < n; ++a)
                        for (std::size_t d = 0; d < 3; ++d)
                            pos(a, d) = R[b * 3 * n + a * 3 + d];
                    // std::get rather than a structured binding: the
                    // trampoline returns a wider tuple than
                    // PotentialBase does, and only the first two
                    // elements are wanted either way.
                    const auto result = (*pot)(pos, types, cell);
                    scratch_energies[b] = std::get<0>(result);
                    const auto& forces = std::get<1>(result);
                    if (forces.rows() !=
                            static_cast<decltype(forces.rows())>(n) ||
                        forces.cols() != 3)
                        throw std::invalid_argument(
                            "PotentialWrapper: force rows do not match atom "
                            "count");
                    if (stride == 0) continue;
                    for (std::size_t a = 0; a < n; ++a)
                        for (std::size_t d = 0; d < 3; ++d)
                            scratch_forces[b * stride + a * 3 + d] =
                                forces(a, d);
                }
                if (B > 0) {
                    // A null energy or force pointer is left untouched,
                    // as the native batch does.
                    if (U != nullptr)
                        std::copy_n(scratch_energies.data(), B, U);
                    if (F != nullptr && stride > 0)
                        std::copy_n(scratch_forces.data(),
                                    scratch_forces.size(), F);
                }
            };
        }
        return wrapper;
    }

    /**
     * @brief C++-only helper: wrap a virtual rgpot::PotentialBase.
     *
     * rgpot does not publish nanobind/pybind types, so Python cannot name
     * this overload. C++ callers that already hold a PotentialBase use
     * this (the caller does not need Potential.hpp in the same TU).
     * Python from_rgpot accepts a bound PotentialBase via the nanobind
     * trampoline, or a callable with the same operator() contract.
     */
    static PotentialWrapper from_rgpot(
        std::shared_ptr<rgpot::PotentialBase> pot);

private:
    ForceBatchFn m_force_batch;
    ForceBatchWithUncertaintyFn m_force_batch_with_uncertainty;
    HvpFn m_hvp;

    template <typename T>
    struct dependent_false : std::false_type { };

    template <typename Result>
    static std::tuple<double, rgpot::types::AtomMatrix, double, double>
    normalize_rgpot_result(Result&& result)
    {
        using Decayed = std::decay_t<Result>;
        constexpr std::size_t arity = std::tuple_size<Decayed>::value;
        if constexpr (arity == 2) {
            auto [energy, forces] = std::forward<Result>(result);
            return {energy, std::move(forces), 0.0, 0.0};
        } else if constexpr (arity == 3) {
            auto [energy, forces, energy_variance] =
                std::forward<Result>(result);
            return {energy, std::move(forces), energy_variance, 0.0};
        } else if constexpr (arity == 4) {
            auto [energy, forces, energy_variance, force_noise_rms] =
                std::forward<Result>(result);
            return {energy, std::move(forces), energy_variance,
                    force_noise_rms};
        } else {
            static_assert(dependent_false<Decayed>::value,
                          "rgpot potential must return (energy, forces) or "
                          "(energy, forces, energy_variance) or "
                          "(energy, forces, energy_variance, "
                          "force_noise_rms)");
        }
    }

    template <typename Caller>
    static PotentialWrapper from_rgpot_caller(Caller caller)
    {
        return PotentialWrapper::from_force_with_uncertainty(
            [caller = std::move(caller)](
                long N, const double* R, const int* atomicNrs, double* F,
                double* U, double* energy_noise_rms, double* force_noise_rms,
                const double* box) mutable {
                // A negative count casts to a huge size_t. Reject it before
                // any allocation, as the batch paths do. Null positions or
                // species are not a readable geometry.
                if (N <= 0 || R == nullptr || atomicNrs == nullptr) {
                    throw std::invalid_argument(
                        "PotentialWrapper: n_atoms must be positive");
                }
                // Build AtomMatrix from flat array (row-major, N x 3)
                rgpot::types::AtomMatrix positions(static_cast<size_t>(N), 3);
                for (long i = 0; i < N; ++i) {
                    positions(static_cast<size_t>(i), 0) = R[3 * i];
                    positions(static_cast<size_t>(i), 1) = R[3 * i + 1];
                    positions(static_cast<size_t>(i), 2) = R[3 * i + 2];
                }

                // Build atmtypes vector
                std::vector<int> atmtypes(atomicNrs, atomicNrs + N);

                // Build box array. A null cell is the open cell the batch
                // fallback already uses.
                std::array<std::array<double, 3>, 3> cell{};
                if (box != nullptr) {
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            cell[static_cast<size_t>(r)]
                                [static_cast<size_t>(c)] = box[r * 3 + c];
                        }
                    }
                }

                // Call the rgpot potential and normalize optional variance.
                auto [energy, forces, pot_energy_variance,
                      pot_force_noise_rms] =
                    normalize_rgpot_result(caller(positions, atmtypes, cell));

                // A force matrix that is not N x 3 would write off the end
                // of the caller buffer. Reject it before any publish.
                if (forces.rows() != static_cast<decltype(forces.rows())>(N) ||
                    forces.cols() != 3)
                    throw std::invalid_argument(
                        "PotentialWrapper: force rows do not match atom count");

                // Validate before publishing. A bad variance throws and
                // must leave energy, forces, and both noise channels as
                // the caller passed them.
                const bool publish_energy_noise = energy_noise_rms != nullptr;
                const double energy_rms =
                    publish_energy_noise
                        ? energyVarianceToRms(pot_energy_variance)
                        : 0.0;
                // A non-finite or negative force RMS is the same class of
                // failure as a rejected energy variance: publish nothing.
                if (force_noise_rms != nullptr &&
                    (!std::isfinite(pot_force_noise_rms) ||
                     pot_force_noise_rms < 0.0))
                    throw std::domain_error(
                        "PotentialWrapper: rgpot force noise RMS must be "
                        "finite and non-negative");

                if (U) *U = energy;

                // Write back forces (row-major N x 3)
                if (F) {
                    for (long i = 0; i < N; ++i) {
                        F[3 * i] = forces(static_cast<size_t>(i), 0);
                        F[3 * i + 1] = forces(static_cast<size_t>(i), 1);
                        F[3 * i + 2] = forces(static_cast<size_t>(i), 2);
                    }
                }
                if (publish_energy_noise) *energy_noise_rms = energy_rms;
                if (force_noise_rms) *force_noise_rms = pot_force_noise_rms;
            });
    }

    explicit PotentialWrapper(ForceWithUncertaintyFn fn, RichForceTag)
        : m_force_with_uncertainty(std::move(fn))
    {
        if (!m_force_with_uncertainty) {
            throw std::invalid_argument(
                "PotentialWrapper: force function must not be null");
        }
    }

    ForceWithUncertaintyFn m_force_with_uncertainty;
};

} /* End namespace pot */

#endif /* PotentialWrapper_h */
