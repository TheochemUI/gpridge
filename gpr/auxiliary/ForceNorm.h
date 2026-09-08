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

}  // namespace gpr
