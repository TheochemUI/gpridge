// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "DecisionTrace.h"

#include <cmath>
#include <fstream>
#include <limits>
#include <mutex>

namespace gpr::policy {
namespace {

double& refitChange() noexcept
{
    static double value = std::numeric_limits<double>::quiet_NaN();
    return value;
}

void writeNumber(std::ostream& out, double value)
{
    if (!std::isfinite(value)) {
        out << "null";
        return;
    }
    out.setf(std::ios::fmtflags(0), std::ios::floatfield);
    out.precision(17);
    out << value;
}

}  // namespace

void noteRefitLogLikChange(double nats) noexcept
{
    if (std::isfinite(nats)) refitChange() = nats;
}

double lastRefitLogLikChange() noexcept
{
    return refitChange();
}

void traceDecision(const DecisionRecord& record)
{
    const char* path = std::getenv("GPRIDGE_POLICY_TRACE");
    if (path == nullptr || path[0] == '\0') return;
    static std::mutex gate;
    std::lock_guard<std::mutex> lock(gate);
    std::ofstream out(path, std::ios::app);
    if (!out) return;
    const char* cell = std::getenv("GPRIDGE_POLICY_CELL");
    if (cell == nullptr) cell = "";
    out << "{\"cell\":\"";
    for (const char* p = cell; *p != '\0'; ++p) {
        if (*p == '"' || *p == '\\') out << '\\';
        out << *p;
    }
    out << "\",\"kind\":\"" << record.kind << "\",\"action\":\""
        << record.action << "\"";
    const struct Field {
        const char* name;
        double value;
    } fields[] = {
        {"sigma_over_tol", record.sigma_over_tol},
        {"residual_over_tol", record.residual_over_tol},
        {"sigma_over_scale", record.sigma_over_scale},
        {"step_over_length", record.step_over_length},
        {"curvature_resolution", record.curvature_resolution},
        {"delta_loglik_nats",
         std::isfinite(record.delta_loglik_nats) ? record.delta_loglik_nats
                                                 : lastRefitLogLikChange()},
        {"evidence_nats", record.evidence_nats},
        {"error_over_sigma", record.error_over_sigma},
        {"outcome", record.outcome},
    };
    for (const auto& field: fields) {
        out << ",\"" << field.name << "\":";
        writeNumber(out, field.value);
    }
    out << "}\n";
}

}  // namespace gpr::policy
