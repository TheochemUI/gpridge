// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#pragma once

#include <cmath>
#include <sstream>
#include <string>

namespace gpr::neb {

/// Inputs to the line the driver prints as `Converged:`.
/// `legacy_result_converged` is the flag the search stored before this
/// claim existed. The claim does not treat that flag as proof.
struct ConvergenceClaimInput {
    double band_max_force = 0.0;
    double ci_true_force = 0.0;
    bool ci_force_measured = false;
    bool climbing_image_only = false;
    double force_bar = 0.0;
    /// "force", "model_noise", "drift", "fixed_point", and the inner
    /// exit names the search already logs.
    std::string stop_name;
    bool saddle_oracled = false;
    bool legacy_result_converged = false;
};

struct ConvergenceClaim {
    bool converged = false;
    std::string message;
};

inline bool isForceStopName(const std::string& name)
{
    return name == "force" || name == "model_noise";
}

inline bool forceUnderBar(double force, double bar)
{
    return std::isfinite(force) && std::isfinite(bar) && bar > 0.0 &&
           force < bar;
}

/// Historical driver rule, kept only so a regression test can show the
/// parent printing `Converged: yes` from the stored flag. Not used by
/// the driver.
inline ConvergenceClaim legacyConvergenceClaim(const ConvergenceClaimInput& in)
{
    ConvergenceClaim claim;
    claim.converged = in.legacy_result_converged && in.saddle_oracled;
    if (!claim.converged) {
        claim.message = "Converged: no";
    } else if (in.stop_name == "model_noise") {
        claim.message = "Converged: yes (model-noise floor)";
    } else {
        claim.message = "Converged: yes";
    }
    return claim;
}

inline std::string formatForce(double force)
{
    std::ostringstream out;
    out.precision(8);
    out << force;
    return out.str();
}

inline ConvergenceClaim noClaim(const std::string& reason)
{
    ConvergenceClaim claim;
    claim.converged = false;
    claim.message = "Converged: no (" + reason + ")";
    return claim;
}

/// `Converged: yes` requires the force the line names, on an oracled
/// saddle, after a force stop. A drift or any other exit is not
/// converged, and the line names that exit. A climbing-image stop
/// names that force and, when the band maximum is still above the
/// bar, says so instead of calling the band converged.
inline ConvergenceClaim claimSearchConvergence(const ConvergenceClaimInput& in)
{
    const std::string reason =
        in.stop_name.empty() ? std::string("not_converged") : in.stop_name;
    if (!isForceStopName(reason)) return noClaim(reason);
    if (!in.saddle_oracled)
        return noClaim("saddle not evaluated on the true PES");

    const bool band_ok = forceUnderBar(in.band_max_force, in.force_bar);
    const bool ci_ok = in.ci_force_measured &&
                       forceUnderBar(in.ci_true_force, in.force_bar);
    if (in.climbing_image_only) {
        if (!ci_ok) {
            return noClaim("climbing-image force " +
                           formatForce(in.ci_true_force) +
                           " eV/A is above " + formatForce(in.force_bar));
        }
        ConvergenceClaim claim;
        claim.converged = true;
        std::ostringstream out;
        out << "Converged: yes (climbing-image force";
        if (reason == "model_noise") out << ", model-noise floor";
        out << ")";
        if (!band_ok) {
            out << "; band max " << formatForce(in.band_max_force)
                << " eV/A is above " << formatForce(in.force_bar);
        }
        claim.message = out.str();
        return claim;
    }
    if (!band_ok) {
        return noClaim("band max force " + formatForce(in.band_max_force) +
                       " eV/A is above " + formatForce(in.force_bar));
    }
    ConvergenceClaim claim;
    claim.converged = true;
    claim.message = reason == "model_noise" ? "Converged: yes (model-noise floor)"
                                            : "Converged: yes";
    return claim;
}

}  // namespace gpr::neb
