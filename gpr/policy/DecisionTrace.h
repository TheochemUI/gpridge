// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_POLICY_DECISION_TRACE_H_
#define GPR_POLICY_DECISION_TRACE_H_

#include <cmath>
#include <cstdlib>

namespace gpr::policy {

/// One decision of the surrogate loop. Every numeric field is a
/// dimensionless model quantity. A non-finite value is written as null.
struct DecisionRecord {
    const char* kind = "";
    const char* action = "";
    double sigma_over_tol = NAN;
    double residual_over_tol = NAN;
    double sigma_over_scale = NAN;
    double step_over_length = NAN;
    /// |curvature| * length_scale / force_scale. How many posterior
    /// force scales the curvature resolves across one length.
    double curvature_resolution = NAN;
    double delta_loglik_nats = NAN;
    double evidence_nats = NAN;
    /// Measured force error divided by the posterior force standard
    /// deviation. The one-nat contradiction test is (ratio^2 - 1) / 2.
    double error_over_sigma = NAN;
    /// Immediate outcome of the action, in the same dimensionless units
    /// as the decision (prediction error over the force tolerance, or
    /// the log-likelihood change a refit produced). Non-finite when the
    /// outcome is not known at the decision.
    double outcome = NAN;
};

inline bool decisionTraceEnabled() noexcept
{
    const char* path = std::getenv("GPRIDGE_POLICY_TRACE");
    return path != nullptr && path[0] != '\0';
}

/// Remember the log-likelihood change, in nats, of the latest refit.
/// Later decision records copy it. A non-finite value is ignored.
void noteRefitLogLikChange(double nats) noexcept;

double lastRefitLogLikChange() noexcept;

/// Append one JSON object. No-op unless GPRIDGE_POLICY_TRACE names a file.
/// GPRIDGE_POLICY_CELL, when set, is copied into the record so a trace
/// from several systems can be split without per-system model numbers.
void traceDecision(const DecisionRecord& record);

}  // namespace gpr::policy

#endif
