// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <exception>
#include <functional>
#include <limits>
#include <string>
#include <utility>

namespace gpr::derivatives {

using Vector = Eigen::VectorXd;
using Matrix = Eigen::MatrixXd;
using HessianAction = std::function<bool(const Vector&, Vector&)>;
using HessianPreparation = std::function<HessianAction(const Vector&)>;
using ForceFunction = std::function<bool(const Vector&, Vector&)>;

/** A type-erased Hessian and Hessian-vector-product provider.
 *
 * False means that the derivative is unavailable or that an input/evaluation
 * was invalid; callback exceptions are caught at this boundary and reported
 * through the optional reason string. Implementations return the Hessian of
 * the energy; force-based providers therefore negate the force Jacobian.
 */
class DerivativeProvider {
public:
    using HessianFunction = std::function<bool(const Vector&, Matrix&)>;
    using HessianVectorFunction =
        std::function<bool(const Vector&, const Vector&, Vector&)>;

    DerivativeProvider() = default;

    DerivativeProvider(HessianFunction hessian,
                       HessianVectorFunction hessian_vector)
        : hessian_(std::move(hessian)),
          hessian_vector_(std::move(hessian_vector))
    {
    }

    [[nodiscard]] explicit operator bool() const noexcept
    {
        return static_cast<bool>(hessian_) &&
               static_cast<bool>(hessian_vector_);
    }

    [[nodiscard]] bool hessian(const Vector& position, Matrix& result,
                               std::string* reason = nullptr) const noexcept
    {
        result.resize(0, 0);
        if (!hessian_) {
            setReason(reason, "derivative provider is unavailable");
            return false;
        }
        if (position.size() == 0 || !position.allFinite()) {
            setReason(reason, "position must be non-empty and finite");
            return false;
        }
        try {
            if (!hessian_(position, result)) {
                result.resize(0, 0);
                setReason(reason, "hessian callback returned false");
                return false;
            }
        } catch (const std::exception& error) {
            result.resize(0, 0);
            setReason(reason, error.what());
            return false;
        } catch (...) {
            result.resize(0, 0);
            setReason(reason, "hessian callback threw non-standard exception");
            return false;
        }
        if (result.rows() != position.size() ||
            result.cols() != position.size()) {
            result.resize(0, 0);
            setReason(reason, "hessian output shape mismatch");
            return false;
        }
        if (!result.allFinite()) {
            result.resize(0, 0);
            setReason(reason, "hessian output contains non-finite entries");
            return false;
        }
        clearReason(reason);
        return true;
    }

    [[nodiscard]] bool hessianVector(
        const Vector& position, const Vector& direction, Vector& result,
        std::string* reason = nullptr) const noexcept
    {
        result.resize(0);
        if (!hessian_vector_) {
            setReason(reason, "derivative provider is unavailable");
            return false;
        }
        if (position.size() == 0 || !position.allFinite()) {
            setReason(reason, "position must be non-empty and finite");
            return false;
        }
        if (direction.size() != position.size() || !direction.allFinite()) {
            setReason(reason,
                      "direction must match position size and be finite");
            return false;
        }
        try {
            if (!hessian_vector_(position, direction, result)) {
                result.resize(0);
                setReason(reason, "hessian-vector callback returned false");
                return false;
            }
        } catch (const std::exception& error) {
            result.resize(0);
            setReason(reason, error.what());
            return false;
        } catch (...) {
            result.resize(0);
            setReason(reason,
                      "hessian-vector callback threw non-standard exception");
            return false;
        }
        if (result.size() != position.size()) {
            result.resize(0);
            setReason(reason, "hessian-vector output size mismatch");
            return false;
        }
        if (!result.allFinite()) {
            result.resize(0);
            setReason(reason,
                      "hessian-vector output contains non-finite entries");
            return false;
        }
        clearReason(reason);
        return true;
    }

private:
    static void setReason(std::string* reason, const char* message) noexcept
    {
        if (reason == nullptr) return;
        try {
            *reason = (message != nullptr && message[0] != '\0')
                          ? message
                          : "derivative evaluation failed";
        } catch (...) {
        }
    }

    static void clearReason(std::string* reason) noexcept
    {
        if (reason != nullptr) reason->clear();
    }

    HessianFunction hessian_;
    HessianVectorFunction hessian_vector_;
};

/** Adapt an analytic Hessian preparation, such as a fitted GP posterior. */
inline DerivativeProvider makeAnalyticDerivativeProvider(
    HessianPreparation prepare)
{
    if (!prepare) return {};
    auto hessian = [prepare](const Vector& position, Matrix& result) {
        const HessianAction action = prepare(position);
        if (!action) return false;
        const Eigen::Index dimension = position.size();
        result.resize(dimension, dimension);
        for (Eigen::Index column = 0; column < dimension; ++column) {
            Vector direction = Vector::Zero(dimension);
            direction(column) = 1.0;
            Vector value;
            if (!action(direction, value) || value.size() != dimension ||
                !value.allFinite())
                return false;
            result.col(column) = value;
        }
        return true;
    };
    auto hessian_vector = [prepare](const Vector& position,
                                    const Vector& direction, Vector& result) {
        const HessianAction action = prepare(position);
        return action && action(direction, result);
    };
    return {std::move(hessian), std::move(hessian_vector)};
}

struct FiniteDifferenceOptions {
    /** The central first-derivative optimum for O(h^2 + epsilon/h). */
    double relativeStep{std::cbrt(std::numeric_limits<double>::epsilon())};
    /** Minimum coordinate scale used when every coordinate vanishes. */
    double coordinateScale{std::numeric_limits<double>::epsilon()};
};

/** Directional finite-difference step derived from the point scale. */
inline double finiteDifferenceDirectionStep(
    const Vector& position, const FiniteDifferenceOptions& options = {})
{
    const double point_scale =
        std::max(options.coordinateScale, position.cwiseAbs().maxCoeff());
    return options.relativeStep * point_scale;
}

/** Per-coordinate finite-difference step derived from the coordinate scale. */
inline double finiteDifferenceCoordinateStep(
    const Vector& position, Eigen::Index column,
    const FiniteDifferenceOptions& options = {})
{
    const double point_scale =
        std::max(options.coordinateScale, position.cwiseAbs().maxCoeff());
    const double coordinate_magnitude = std::abs(position(column));
    const double scale =
        coordinate_magnitude >
                std::numeric_limits<double>::epsilon() * point_scale
            ? std::max(options.coordinateScale, coordinate_magnitude)
            : point_scale;
    return options.relativeStep * scale;
}

namespace detail {

inline bool evaluateForce(const ForceFunction& force, const Vector& position,
                          Vector& result)
{
    result.resize(0);
    return force && force(position, result) &&
           result.size() == position.size() && result.allFinite();
}

inline bool validOptions(const FiniteDifferenceOptions& options)
{
    return options.relativeStep > 0.0 && std::isfinite(options.relativeStep) &&
           options.coordinateScale > 0.0 &&
           std::isfinite(options.coordinateScale);
}

inline bool scaledDirectionUnit(const Vector& direction, Vector& unit,
                                double& norm)
{
    if (direction.size() == 0 || !direction.allFinite()) return false;
    const double scale = direction.cwiseAbs().maxCoeff();
    if (!(scale > 0.0) || !std::isfinite(scale)) return false;
    const Vector scaled = direction / scale;
    const double scaled_norm = scaled.norm();
    norm = scale * scaled_norm;
    if (!(norm > 0.0) || !std::isfinite(norm)) return false;
    unit = scaled / scaled_norm;
    return unit.allFinite();
}

}  // namespace detail

/** Central differences of a physical force F=-grad(E).
 *
 * Steps are relative to each coordinate for a full Hessian and to the
 * infinity norm of the point for an HVP. The representable displacement,
 * rather than twice the requested step, is used as the denominator.
 */
inline DerivativeProvider makeFiniteDifferenceForceProvider(
    ForceFunction force, FiniteDifferenceOptions options = {})
{
    if (!force || !detail::validOptions(options)) return {};
    auto hessian = [force, options](const Vector& position, Matrix& result) {
        const Eigen::Index dimension = position.size();
        result.resize(dimension, dimension);
        for (Eigen::Index column = 0; column < dimension; ++column) {
            const double step =
                finiteDifferenceCoordinateStep(position, column, options);
            Vector positive = position;
            Vector negative = position;
            positive(column) += step;
            negative(column) -= step;
            const double separation = positive(column) - negative(column);
            Vector positive_force, negative_force;
            if (!(separation > 0.0) || !std::isfinite(separation) ||
                !detail::evaluateForce(force, positive, positive_force) ||
                !detail::evaluateForce(force, negative, negative_force))
                return false;
            result.col(column) =
                -(positive_force - negative_force) / separation;
        }
        return true;
    };
    auto hessian_vector = [force, options](const Vector& position,
                                           const Vector& direction,
                                           Vector& result) {
        Vector unit;
        double direction_norm = 0.0;
        if (!detail::scaledDirectionUnit(direction, unit, direction_norm))
            return false;
        const double step = finiteDifferenceDirectionStep(position, options);
        const Vector positive = position + step * unit;
        const Vector negative = position - step * unit;
        const double separation = (positive - negative).dot(unit);
        Vector positive_force, negative_force;
        if (!(separation > 0.0) || !std::isfinite(separation) ||
            !detail::evaluateForce(force, positive, positive_force) ||
            !detail::evaluateForce(force, negative, negative_force))
            return false;
        result =
            (-(positive_force - negative_force) / separation) * direction_norm;
        return true;
    };
    return {std::move(hessian), std::move(hessian_vector)};
}

#ifdef GPR_ENZYME_TOOLCHAIN_DETECTED
inline constexpr bool kEnzymeToolchainDetected = true;
#else
inline constexpr bool kEnzymeToolchainDetected = false;
#endif

/** The Enzyme bridge is intentionally unavailable until its ABI is pinned. */
inline constexpr bool kEnzymeDerivativeProviderAvailable = false;

/** Reserved source-compatible factory for the optional Enzyme bridge. */
inline DerivativeProvider makeEnzymeDerivativeProvider(const ForceFunction&)
{
    return {};
}

}  // namespace gpr::derivatives
