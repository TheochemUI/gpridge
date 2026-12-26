#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "../Enums.h"
#include "../linalg/SafeMath.h"

namespace gpr {

/** An omitted norm preserves the search's dimension-dependent default. */
inline std::optional<ConvergenceNormType> parseForceNorm(std::string_view name)
{
    if (name.empty() || name == "auto") return std::nullopt;
    if (name == "l2" || name == "l2_norm" || name == "l2Norm" ||
        name == "l2Euclidean")
        return ConvergenceNormType::L2_NORM;
    if (name == "linf" || name == "linf_norm" || name == "linfNorm" ||
        name == "maxComponentLinf")
        return ConvergenceNormType::LINF_NORM;
    if (name == "max_force_on_atom" || name == "maxForceOnAtom" ||
        name == "maxAtomL2")
        return ConvergenceNormType::MAX_FORCE_ON_ATOM;
    throw std::invalid_argument("unknown convergence force norm: " +
                                std::string(name));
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

/** @brief Select the atomic norm for Cartesian triples and L2 otherwise. */
inline ConvergenceNormType defaultForceNorm(Eigen::Index dof)
{
    return dof % 3 == 0 ? ConvergenceNormType::MAX_FORCE_ON_ATOM
                        : ConvergenceNormType::L2_NORM;
}

namespace detail {

// Each atom contributes the length of one Cartesian triple. Bind a strided
// row once and batch the norms so the workspace stays independent of system
// size for contiguous forces.
inline double atomicForceNorm(const Eigen::Ref<const Eigen::VectorXd>& force,
                              bool dual)
{
    if (force.size() % 3 != 0) return std::numeric_limits<double>::infinity();
    std::array<double, 64> lengths;
    const auto atoms = static_cast<std::size_t>(force.size() / 3);
    double result = 0.0;
    for (std::size_t i = 0; i < atoms; i += lengths.size()) {
        const auto count = std::min(atoms - i, lengths.size());
        safemath::blueNorm2Rows(force.data() + 3 * i, count, 3, lengths.data());
        for (std::size_t j = 0; j < count; ++j)
            result = dual ? result + lengths[j] : std::max(result, lengths[j]);
    }
    return result;
}

}  // namespace detail

/** @brief Force magnitude in the selected convergence norm. */
template <class Derived>
double forceNorm(const Eigen::MatrixBase<Derived>& force,
                 ConvergenceNormType norm)
{
    if (force.size() == 0 || !force.allFinite())
        return std::numeric_limits<double>::infinity();
    switch (norm) {
        case ConvergenceNormType::LINF_NORM:
            return force.cwiseAbs().maxCoeff();
        case ConvergenceNormType::MAX_FORCE_ON_ATOM:
            return detail::atomicForceNorm(force.template cast<double>(),
                                           false);
        case ConvergenceNormType::L2_NORM:
        default:
            return safemath::blueNorm2(force);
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
        case ConvergenceNormType::MAX_FORCE_ON_ATOM:
            return detail::atomicForceNorm(direction.template cast<double>(),
                                           true);
        case ConvergenceNormType::L2_NORM:
        default:
            return safemath::blueNorm2(direction);
    }
}

}  // namespace gpr
