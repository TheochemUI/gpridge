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
#include <stdexcept>
#include <string>
#include <utility>

namespace gpr::derivatives {

using Vector = Eigen::VectorXd;
using Matrix = Eigen::MatrixXd;
using HessianAction = std::function<bool(const Vector&, Vector&)>;
using HessianPreparation = std::function<HessianAction(const Vector&)>;
using ForceFunction = std::function<bool(const Vector&, Vector&)>;

/** @brief A type-erased Hessian and Hessian-vector-product provider.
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
        if (direction.cwiseAbs().maxCoeff() == 0.0) {
            setReason(reason, "direction must be non-zero");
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
            *reason = (message && message[0]) ? message
                                              : "derivative evaluation failed";
        } catch (...) {
            reason->clear();
        }
    }

    static void clearReason(std::string* reason) noexcept
    {
        if (reason != nullptr) reason->clear();
    }

    HessianFunction hessian_;
    HessianVectorFunction hessian_vector_;
};

/** @brief Adapt an analytic Hessian preparation, such as a fitted GP posterior.
 */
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
    /** Optimal dimensionless central-difference step h_0 = cbrt(epsilon).
     *
     * On characteristic coordinate scale s_i = max(|x_i|, scale_i), the
     * centered stencil (F(x + h_i e_i) - F(x - h_i e_i)) / (2 h_i) has Taylor
     * truncation remainder (h_i^2 / 6) d^3F/dx_i^3 ~ O((h_i / s_i)^2) and
     * IEEE-754 force evaluation/subtraction roundoff O(epsilon ||F|| / h_i).
     * Minimizing (h_i / s_i)^2 + epsilon (s_i / h_i) over h_0 = h_i / s_i
     * balances the two errors at h_0 = cbrt(epsilon).
     */
    double relativeStep{std::cbrt(std::numeric_limits<double>::epsilon())};
    /** Uniform characteristic coordinate length floor in chart units. */
    double coordinateScale{1.0};
    /** Optional per-coordinate characteristic length floors scale_i > 0.
     * When empty, every coordinate uses coordinateScale (default 1.0).
     */
    Vector coordinateScales{};
};

namespace detail {

inline void validateStepOptions(const FiniteDifferenceOptions& options)
{
    if (!(options.relativeStep > 0.0) || !std::isfinite(options.relativeStep))
        throw std::invalid_argument("relativeStep must be finite and positive");
    if (!(options.coordinateScale > 0.0) ||
        !std::isfinite(options.coordinateScale))
        throw std::invalid_argument(
            "coordinateScale must be finite and positive");
    if (options.coordinateScales.size() > 0 &&
        (!options.coordinateScales.allFinite() ||
         !(options.coordinateScales.array() > 0.0).all()))
        throw std::invalid_argument(
            "coordinateScales entries must be finite and positive");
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

inline void setStepReason(std::string* reason, const char* message) noexcept
{
    if (reason == nullptr) return;
    try {
        *reason =
            (message && message[0]) ? message : "finite-difference step failed";
    } catch (...) {
        reason->clear();
    }
}

template <typename Step>
inline bool evaluateStep(double& result, std::string* reason,
                         Step&& step) noexcept
{
    result = 0.0;
    try {
        result = step();
        if (reason != nullptr) reason->clear();
        return true;
    } catch (const std::exception& error) {
        setStepReason(reason, error.what());
        return false;
    } catch (...) {
        setStepReason(reason, "finite-difference step failed");
        return false;
    }
}

}  // namespace detail

/** @brief Characteristic coordinate length floor scale_i for column.
 *
 * @throws std::invalid_argument if a configured scale is non-finite or not
 * positive.
 * @throws std::out_of_range if column is negative or not represented by
 * coordinateScales.
 */
inline double coordinateCharacteristicScale(
    Eigen::Index column, const FiniteDifferenceOptions& options = {})
{
    if (column < 0) throw std::out_of_range("coordinate column is negative");
    detail::validateStepOptions(options);
    if (options.coordinateScales.size() == 0) return options.coordinateScale;
    if (column >= options.coordinateScales.size())
        throw std::out_of_range("coordinate column exceeds coordinateScales");
    return options.coordinateScales(column);
}

/** @brief Non-throwing characteristic-scale query.
 *
 * On failure, returns false, resets result to zero and records the validation
 * error through reason when provided.
 */
inline bool coordinateCharacteristicScale(
    Eigen::Index column, double& result,
    const FiniteDifferenceOptions& options = {},
    std::string* reason = nullptr) noexcept
{
    return detail::evaluateStep(result, reason, [&] {
        return coordinateCharacteristicScale(column, options);
    });
}

/** @brief Per-coordinate central-difference step h_i = h_0 * max(|x_i|,
 * scale_i).
 *
 * @throws std::invalid_argument if position or an option is invalid, or if
 * coordinateScales does not match position.
 * @throws std::out_of_range if column does not index position.
 */
inline double finiteDifferenceCoordinateStep(
    const Vector& position, Eigen::Index column,
    const FiniteDifferenceOptions& options = {})
{
    if (options.coordinateScales.size() != 0 &&
        options.coordinateScales.size() != position.size())
        throw std::invalid_argument(
            "coordinateScales must match the position dimension");
    if (column < 0 || column >= position.size())
        throw std::out_of_range("coordinate column exceeds position");
    detail::validateStepOptions(options);
    if (!position.allFinite())
        throw std::invalid_argument("position must be finite");
    const double scale_i = coordinateCharacteristicScale(column, options);
    return options.relativeStep * std::max(std::abs(position(column)), scale_i);
}

/** @brief Non-throwing per-coordinate step query.
 *
 * On failure, returns false, resets result to zero and records the validation
 * error through reason when provided.
 */
inline bool finiteDifferenceCoordinateStep(
    const Vector& position, Eigen::Index column, double& result,
    const FiniteDifferenceOptions& options = {},
    std::string* reason = nullptr) noexcept
{
    return detail::evaluateStep(result, reason, [&] {
        return finiteDifferenceCoordinateStep(position, column, options);
    });
}

/** @brief Directional central-difference step
 * h = max(h_0 / M, max_i h_i), where u is the normalized direction,
 * M = max_i(|u_i| / max(|x_i|, scale_i)) and
 * h_i = cbrt(epsilon |x_i| / (4 M^2 |u_i|)) is the rounding-limited step of a
 * coordinate that the direction moves.
 *
 * The base step h_0 / M moves the coordinate with the largest weight by
 * h_0 max(|x_i|, scale_i). A coordinate with a small weight |u_i| moves by
 * only h |u_i|, which can be below the spacing of the floating-point numbers
 * near x_i, so that x_i + h u_i rounds back to x_i and the stencil silently
 * drops that coordinate. Its displacement then carries a relative rounding
 * error up to epsilon |x_i| / (2 h |u_i|) while the truncation error of the
 * stencil is (h M)^2. Their sum E(h) = (h M)^2 + epsilon |x_i| / (2 h |u_i|)
 * has E'(h) = 2 h M^2 - epsilon |x_i| / (2 h^2 |u_i|), which vanishes where
 * 4 M^2 |u_i| h^3 = epsilon |x_i|, and E''(h_i) = 6 M^2 > 0, so E is smallest
 * at h_i above. The step is raised to that value whenever it exceeds the base
 * step. Components with |u_i| <= sqrt(epsilon) max_j |u_j| change the action
 * by less than sqrt(epsilon) of its scale and do not raise the step.
 *
 * Position, direction and options are validated once per call.
 *
 * @throws std::invalid_argument if position, direction, or an option is
 * invalid, or if coordinateScales does not match position.
 */
inline double finiteDifferenceDirectionStep(
    const Vector& position, const Vector& direction,
    const FiniteDifferenceOptions& options = {})
{
    if (position.size() == 0)
        throw std::invalid_argument("position must be non-empty");
    if (direction.size() != position.size())
        throw std::invalid_argument(
            "direction must match the position dimension");
    if (options.coordinateScales.size() != 0 &&
        options.coordinateScales.size() != position.size())
        throw std::invalid_argument(
            "coordinateScales must match the position dimension");
    detail::validateStepOptions(options);
    if (!position.allFinite())
        throw std::invalid_argument("position must be finite");
    Vector unit;
    double direction_norm = 0.0;
    if (!detail::scaledDirectionUnit(direction, unit, direction_norm))
        throw std::invalid_argument(
            "direction must be non-zero and finite with finite norm");
    const bool per_coordinate = options.coordinateScales.size() != 0;
    double inverse_step_scale = 0.0;
    for (Eigen::Index i = 0; i < position.size(); ++i) {
        const double scale_i = per_coordinate ? options.coordinateScales(i)
                                              : options.coordinateScale;
        const double characteristic = std::max(std::abs(position(i)), scale_i);
        inverse_step_scale =
            std::max(inverse_step_scale, std::abs(unit(i)) / characteristic);
    }
    double step = options.relativeStep / inverse_step_scale;
    const double epsilon = std::numeric_limits<double>::epsilon();
    const double weight_floor = std::sqrt(epsilon) * unit.cwiseAbs().maxCoeff();
    for (Eigen::Index i = 0; i < position.size(); ++i) {
        const double weight = std::abs(unit(i));
        if (!(weight > weight_floor)) continue;
        const double rounding_limited =
            std::cbrt(0.25 * epsilon * std::abs(position(i)) /
                      (weight * inverse_step_scale * inverse_step_scale));
        if (std::isfinite(rounding_limited)) {
            step = std::max(step, rounding_limited);
        }
    }
    return step;
}

/** @brief Non-throwing directional step query.
 *
 * On failure, returns false, resets result to zero and records the validation
 * error through reason when provided.
 */
inline bool finiteDifferenceDirectionStep(
    const Vector& position, const Vector& direction, double& result,
    const FiniteDifferenceOptions& options = {},
    std::string* reason = nullptr) noexcept
{
    return detail::evaluateStep(result, reason, [&] {
        return finiteDifferenceDirectionStep(position, direction, options);
    });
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
    if (!(options.relativeStep > 0.0) || !std::isfinite(options.relativeStep) ||
        !(options.coordinateScale > 0.0) ||
        !std::isfinite(options.coordinateScale)) {
        return false;
    }
    if (options.coordinateScales.size() > 0 &&
        (!options.coordinateScales.allFinite() ||
         !(options.coordinateScales.array() > 0.0).all())) {
        return false;
    }
    return true;
}

}  // namespace detail

/** @brief Central differences of a physical force F=-grad(E).
 *
 * Steps are relative to each coordinate for a full Hessian and to the
 * direction-weighted characteristic scale for an HVP. The representable
 * displacement, rather than twice the requested step, is used as the
 * denominator.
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
        const double step =
            finiteDifferenceDirectionStep(position, direction, options);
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

/** @brief The Enzyme bridge is unavailable until its ABI is pinned. */
inline constexpr bool kEnzymeDerivativeProviderAvailable = false;

/** @brief Reserved source-compatible factory for the optional Enzyme bridge. */
inline DerivativeProvider makeEnzymeDerivativeProvider(const ForceFunction&)
{
    return {};
}

}  // namespace gpr::derivatives
