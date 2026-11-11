// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#pragma once

#include <Eigen/Dense>

#include <array>
#include <cmath>

#include "../auxiliary/ElementPairContactFloor.h"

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

/// The parent held the climb after the stepper reset even when the
/// restore returned false. A failed restore leaves the flag clear, and
/// the flag is stored before the reset.
inline bool holdRejectedClimb(bool restored)
{
    return restored;
}

struct ContactProjection {
    ContactAcquisition decision = ContactAcquisition::Reject;
    Eigen::VectorXd geometry;
};

/// Project a violated acquisition along the step of the image it
/// replaces. `image_positions` is that image now. `proposed` is the
/// candidate. The floor walks the segment from the image to the
/// candidate and stops at the boundary. The image is the origin
/// because that segment is the step the band would take. A neighbour
/// image is a different frame, and the candidate is the end of the
/// step, not its start.
inline ContactProjection projectViolatedAcquisition(
    const gpr::geometry::ElementPairContactFloor& floor,
    const Eigen::VectorXd& image_positions, const Eigen::VectorXd& proposed,
    const std::array<double, 9>& cell)
{
    ContactProjection out;
    const Eigen::VectorXd projected =
        floor.limitStep(image_positions, proposed, cell);
    const bool moved = projected.size() == image_positions.size() &&
                       projected.allFinite() &&
                       (projected - image_positions).norm() > 1.0e-12;
    const bool inside =
        projected.allFinite() && !floor.violated(projected, cell);
    out.decision = contactAcquisitionDecision(true, inside, moved);
    if (out.decision == ContactAcquisition::EvaluateProjected)
        out.geometry = projected;
    return out;
}

}  // namespace gpr::neb
