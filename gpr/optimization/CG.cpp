#include "CG.h"

#include <cmath>

#include "CG.h"

namespace gpr {
namespace optim {

CG::CG() { }

CG::~CG() { }

void CG::execute(const Coord& F, CGInfo& info,
                 Eigen::VectorXd& search_direction)
{
    // The force F is equivalent to the negative gradient.
    // In optimization, we typically work with forces, which point
    // "downhill" towards the minimum.
    Eigen::VectorXd current_force = F.extractEigenVector();

    // On the very first step, there is no prior history.
    // The search direction is simply the direction of steepest descent (the
    // force).
    if (!info.initialized) {
        search_direction = current_force;

        // Initialize the history for the next iteration
        info.forceOld = current_force;
        info.directionOld = search_direction;
        info.initialized = true;
        return;
    }

    // --- Polak-Ribiere Conjugate Gradient Logic ---
    // This logic is adapted from the EON ConjugateGradients::getStep method.

    double gamma = 0.0;
    double b = info.forceOld.squaredNorm();

    // Avoid division by zero if the old force was negligible.
    if (b > 1e-12) {
        // This is the Polak-Ribiere condition. If the new force is nearly
        // orthogonal to the old one, we reset to steepest descent.
        double a = std::fabs(current_force.dot(info.forceOld));
        if (a < 0.5 * b) {
            // Polak-Ribiere formula for gamma
            gamma = current_force.dot(current_force - info.forceOld) / b;
        }
        // If the condition (a < 0.5 * b) is false, gamma remains 0,
        // which effectively resets the search to the steepest descent
        // direction.
    }

    // To ensure a descent direction, gamma should not be negative.
    // If it is, we reset to steepest descent by forcing gamma = 0.
    if (gamma < 0.0) {
        gamma = 0.0;
    }

    // The new search direction is a combination of the current force (steepest
    // descent) and the previous search direction.
    search_direction = current_force + gamma * info.directionOld;

    // --- Update History ---
    // Save the current state to be used as history in the next iteration.
    info.forceOld = current_force;
    info.directionOld = search_direction;
}

}  // namespace optim
}  // namespace gpr
