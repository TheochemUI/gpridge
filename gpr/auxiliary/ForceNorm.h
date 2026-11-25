#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "../Enums.h"

namespace gpr {

/** An omitted norm preserves the search's dimension-dependent default. */
inline std::optional<ConvergenceNormType> parseForceNorm(std::string_view name)
{
    if (name.empty() || name == "auto") return std::nullopt;
    if (name == "l2" || name == "l2_norm" || name == "l2Norm")
        return ConvergenceNormType::L2_NORM;
    if (name == "linf" || name == "linf_norm" || name == "linfNorm")
        return ConvergenceNormType::LINF_NORM;
    if (name == "max_force_on_atom" || name == "maxForceOnAtom")
        return ConvergenceNormType::MAX_FORCE_ON_ATOM;
    throw std::invalid_argument(
        "unknown convergence force norm: '" + std::string(name) +
        "'. Valid values: '', 'auto', 'l2', 'l2_norm', 'l2Norm', 'linf', "
        "'linf_norm', 'linfNorm', 'max_force_on_atom', 'maxForceOnAtom'.");
}

inline std::string_view forceNormName(std::optional<ConvergenceNormType> norm)
{
    if (!norm) return "auto";
    switch (*norm) {
        case ConvergenceNormType::L2_NORM:
            return "l2";
        case ConvergenceNormType::LINF_NORM:
            return "linf";
        case ConvergenceNormType::MAX_FORCE_ON_ATOM:
            return "max_force_on_atom";
    }
    throw std::invalid_argument("invalid convergence force norm");
}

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

/** Dual norm bounding the magnitude of direction dot force by
 * ||direction||_* ||force||. */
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
