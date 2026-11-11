// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#pragma once

namespace gpr::neb {

/// What to do with an acquisition that may sit inside a contact floor.
/// The parent rejected every violated proposal before evaluation. A
/// projection that lands inside the floor and actually moves is evaluated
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

}  // namespace gpr::neb
