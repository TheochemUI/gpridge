// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#pragma once

#include <cmath>

namespace gpr::neb {

/// What to do with an acquisition that may sit inside a contact floor.
/// The parent rejected every violated proposal before evaluation. A
/// projection that is inside the floor and actually moves is evaluated
/// instead, so a rearrangement at the boundary does not end the cell.
enum class ContactAcquisition {
    EvaluateAsProposed,
    EvaluateProjected,
    Reject,
};

inline ContactAcquisition contactAcquisitionDecision(bool violated,
                                                    bool projection_admissible,
                                                    bool projection_moved)
{
    if (!violated) return ContactAcquisition::EvaluateAsProposed;
    if (projection_admissible && projection_moved)
        return ContactAcquisition::EvaluateProjected;
    return ContactAcquisition::Reject;
}

/// Reject a measured climb that leaves the ridge by a large factor.
/// Rises that stay at or below 1 eV/A, and creeps such as 2.70 to 2.89,
/// are left to the tolerance-edge handler. Oxirane's 3.68 to 21 is not.
inline bool shouldRejectLargeForceClimb(double previous_true_force,
                                       double current_true_force)
{
    if (!(std::isfinite(previous_true_force) &&
          std::isfinite(current_true_force)))
        return false;
    if (!(previous_true_force > 1.0)) return false;
    if (!(current_true_force > previous_true_force)) return false;
    const double rise = current_true_force - previous_true_force;
    const double factor = current_true_force / previous_true_force;
    return factor >= 2.0 && rise >= 1.0;
}

/// After a large-force climb is restored, the Barzilai-Borwein
/// correction must not move that image with the rejected force, and
/// the previous measured position must stay the previous record.
inline bool bbCorrectionAllowedAfterClimb(bool rejected_climb_held)
{
    return !rejected_climb_held;
}

inline bool keepPreviousCiRecord(bool rejected_climb_held)
{
    return rejected_climb_held;
}

}  // namespace gpr::neb
