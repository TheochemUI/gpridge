#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <limits>

#include "../Enums.h"

namespace gpr {

/** Force magnitude in the selected convergence norm. */
template <class Derived>
double forceNorm(const Eigen::MatrixBase<Derived>& force,
                 ConvergenceNormType norm)
{
    if (force.size() == 0 || !force.allFinite())
        return std::numeric_limits<double>::infinity();
    switch (norm) {
        case ConvergenceNormType::LINF_NORM:
            return force.cwiseAbs().maxCoeff();
        case ConvergenceNormType::MAX_FORCE_ON_ATOM: {
            if (force.size() % 3 != 0)
                return std::numeric_limits<double>::infinity();
            double maximum = 0.0;
            for (Eigen::Index i = 0; i < force.size(); i += 3)
                maximum =
                    std::max(maximum, force.template segment<3>(i).norm());
            return maximum;
        }
        case ConvergenceNormType::L2_NORM:
        default:
            return force.norm();
    }
}

/** Dual norm bounding |direction dot force| by ||direction||_* ||force||. */
template <class Derived>
double forceDualNorm(const Eigen::MatrixBase<Derived>& direction,
                     ConvergenceNormType norm)
{
    if (direction.size() == 0 || !direction.allFinite())
        return std::numeric_limits<double>::infinity();
    switch (norm) {
        case ConvergenceNormType::LINF_NORM:
            return direction.cwiseAbs().sum();
        case ConvergenceNormType::MAX_FORCE_ON_ATOM: {
            if (direction.size() % 3 != 0)
                return std::numeric_limits<double>::infinity();
            double total = 0.0;
            for (Eigen::Index i = 0; i < direction.size(); i += 3)
                total += direction.template segment<3>(i).norm();
            return total;
        }
        case ConvergenceNormType::L2_NORM:
        default:
            return direction.norm();
    }
}

}  // namespace gpr
