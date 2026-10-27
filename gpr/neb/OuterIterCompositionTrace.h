// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file OuterIterCompositionTrace.h
 * @brief Composition-level per-outer-iteration snapshot for gpNEB regression.
 *
 * Captures the decision state of one outer loop iteration (oracle target,
 * theta, barrier estimate, convergence certificates, CI index, max oracle
 * force) without scattering printf. Opt-in via
 * GPNEBConfig::record_composition_trace; records land in
 * GPNEBResult::composition_trace.
 *
 * Golden files use a deterministic text format (no timestamps/pointers).
 * Regenerate with env GPR_REGEN_GOLDEN=1 when running the gtest harness.
 */

#ifndef GPR_NEB_OUTER_ITER_COMPOSITION_TRACE_H_
#define GPR_NEB_OUTER_ITER_COMPOSITION_TRACE_H_

#include <string>
#include <vector>

namespace gpr {
namespace neb {

/// Named convergence-certificate bits evaluated at the end of an outer iter.
/// These mirror the composition of predicates in the GP-OIE / AIE outer loop
/// (not the unit-tested detail:: helpers in isolation).
struct OuterIterCompositionCertificates {
    /// Every intermediate image carries current oracle-grade data
    /// (N_uneval==0).
    bool n_uneval_zero = false;
    /// Whole-band max oracle/NEB force below effective model-noise tolerance.
    bool mep_force_ok = false;
    /// Climbing-image force below tol, or CI inactive (vacuous pass).
    bool ci_force_ok = false;
    /// True-PES saddle energy certificate at the CI index.
    bool true_saddle_energy = false;
    /// CI-adjacent perpendicular-force certificate (non-vacuous).
    bool ci_adjacent_perp = false;
    /// AIE/Standard path: outerConvergenceCertifiedByTolerance.
    bool force_tolerance = false;
    /// Composite: accepted via climbing_image_converged_only branch.
    bool certified_ci_only_branch = false;
    /// Composite: accepted via full-band N_uneval==0 branch.
    bool certified_full_band_branch = false;
    /// Composite: accepted via OCI/MMF outer_iter_hook certification.
    bool certified_hook_branch = false;
};

/**
 * @brief One outer-iteration composition snapshot.
 *
 * Deterministic content only: integers, bools, and doubles from the PES /
 * surrogate state. No wall-clock, no heap addresses.
 */
struct OuterIterCompositionTraceRecord {
    int outer_idx = 0;
    /// Primary oracle acquisition target for this outer (worst_idx / AIE
    /// sentinel -1 when all images re-evaluated).
    int oracle_target_image = -1;
    /// GP hyperparameter vector when a surrogate is live:
    ///   [magn_sigma2, sigma2_noise, length_scale_0, ...].
    /// Empty for Standard / model-free OIE fixtures.
    std::vector<double> theta;
    /// Forward barrier estimate E_max - E_reactant at this outer.
    double barrier_estimate = 0.0;
    OuterIterCompositionCertificates certificates;
    /// Climbing-image index when active; -1 when inactive.
    int ci_index = -1;
    /// Max intermediate NEB force (oracle-grade where available).
    double max_oracle_force = 0.0;
    /// Count of intermediate images still lacking current oracle data.
    int n_uneval = -1;
    bool ci_active = false;
};

/// Bump when the on-disk golden format changes incompatibly.
inline constexpr int kCompositionTraceFormatVersion = 1;

/// Canonical text serialization used by golden files and exact-match asserts.
[[nodiscard]] std::string formatCompositionTrace(
    const std::vector<OuterIterCompositionTraceRecord>& records);

[[nodiscard]] bool parseCompositionTrace(
    const std::string& text, std::vector<OuterIterCompositionTraceRecord>& out,
    std::string* error = nullptr);

[[nodiscard]] bool writeCompositionTraceFile(
    const std::string& path,
    const std::vector<OuterIterCompositionTraceRecord>& records);

[[nodiscard]] bool readCompositionTraceFile(
    const std::string& path, std::vector<OuterIterCompositionTraceRecord>& out,
    std::string* error = nullptr);

/// True when canonical serializations are identical (golden check).
[[nodiscard]] bool compositionTracesTextuallyEqual(
    const std::vector<OuterIterCompositionTraceRecord>& a,
    const std::vector<OuterIterCompositionTraceRecord>& b);

/// Golden check tolerant to last-ULP floating-point drift. The structural and
/// decision fields (indices, counts, ci_active, every certificate flag, and
/// the theta length) must match exactly; the continuous fields
/// (barrier_estimate, max_oracle_force, each theta value) match within
/// atol plus rtol times the magnitude of the expected value. Exact string equality is too strict for a trace
/// that carries 17-significant-figure reductions whose ordering drifts (e.g.
/// a cuSOLVER GPU/CPU-fallback path), where a decision-identical run differs
/// only in the trailing digits. @p mismatch, when non-null, receives a
/// human-readable description of the first divergence.
[[nodiscard]] bool compositionTracesNumericallyClose(
    const std::vector<OuterIterCompositionTraceRecord>& got,
    const std::vector<OuterIterCompositionTraceRecord>& expected, double rtol,
    double atol, std::string* mismatch = nullptr);

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_OUTER_ITER_COMPOSITION_TRACE_H_
