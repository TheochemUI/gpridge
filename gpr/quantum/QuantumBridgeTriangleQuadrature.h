// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <vector>

#include "QuantumBridgeSimplexIntegral.h"
namespace quantumbridge::secondcumulantdetail {
using Flat = quantumbridge::detail::Flat;
struct TensorNode {
    Real coordinate{};
    Real kronrod{};
    Real gauss{};
};
struct Rectangle {
    Real left{};
    Real right{};
    Real bottom{};
    Real top{};
    Flat integral;
    Flat error;
    Flat firstAxisError;
    Flat secondAxisError;
};
struct TensorSums {
    Flat kk;
    Flat kg;
    Flat gk;
    Flat gg;
    Flat absolute;
};
inline TensorNode tensorNode(std::size_t index)
{
    TensorNode node;
    if (index == 14) {
        node.kronrod = quantumbridge::quadrature::kronrod[7];
        node.gauss = quantumbridge::quadrature::gauss[3];
        return node;
    }
    const auto j = index / 2;
    node.coordinate =
        (index % 2 ? 1.L : -1.L) * quantumbridge::quadrature::nodes[j];
    node.kronrod = quantumbridge::quadrature::kronrod[j];
    node.gauss = j % 2 ? quantumbridge::quadrature::gauss[j / 2] : 0;
    return node;
}
inline TensorSums tensorSums(std::size_t dimension)
{
    if (dimension == 0)
        throw std::invalid_argument("Nonempty quadrature vector required");
    TensorSums result;
    result.kk.assign(dimension, 0);
    result.kg.assign(dimension, 0);
    result.gk.assign(dimension, 0);
    result.gg.assign(dimension, 0);
    result.absolute.assign(dimension, 0);
    return result;
}
inline void accumulateTensor(TensorSums &sums, const Flat &value,
                             const TensorNode &a, const TensorNode &b)
{
    if (sums.kk.empty()) sums = tensorSums(value.size());
    if (value.size() != sums.kk.size())
        throw std::invalid_argument(
            "Tensor quadrature vector dimensions differ");
    for (std::size_t k = 0; k < value.size(); ++k) {
        quantumbridge::detail::finite(value[k]);
        sums.kk[k] += a.kronrod * b.kronrod * value[k];
        sums.kg[k] += a.kronrod * b.gauss * value[k];
        sums.gk[k] += a.gauss * b.kronrod * value[k];
        sums.gg[k] += a.gauss * b.gauss * value[k];
        sums.absolute[k] += a.kronrod * b.kronrod * std::abs(value[k]);
    }
}
inline Rectangle finishTensorPanel(Rectangle rectangle, const TensorSums &sums)
{
    const Real scale = (rectangle.right - rectangle.left) *
                       (rectangle.top - rectangle.bottom) / 4;
    rectangle.integral.resize(sums.kk.size());
    rectangle.error.resize(sums.kk.size());
    rectangle.firstAxisError.resize(sums.kk.size());
    rectangle.secondAxisError.resize(sums.kk.size());
    for (std::size_t k = 0; k < sums.kk.size(); ++k) {
        Real difference = std::max(std::abs(sums.kk[k] - sums.kg[k]),
                                   std::abs(sums.kk[k] - sums.gk[k]));
        difference = std::max(difference, std::abs(sums.kk[k] - sums.gg[k]));
        difference =
            std::max(difference, 64 * std::numeric_limits<Real>::epsilon() *
                                     sums.absolute[k]);
        rectangle.integral[k] = scale * sums.kk[k];
        rectangle.error[k] = scale * difference;
        rectangle.firstAxisError[k] = scale * std::abs(sums.kk[k] - sums.gk[k]);
        rectangle.secondAxisError[k] =
            scale * std::abs(sums.kk[k] - sums.kg[k]);
    }
    return rectangle;
}
template <class Function>
Rectangle rectanglePanel(Real left, Real right, Real bottom, Real top,
                         const Function &function, std::size_t &evaluations)
{
    if (!(left < right && bottom < top))
        throw std::invalid_argument(
            "Ordered tensor quadrature bounds required");
    if (std::numeric_limits<std::size_t>::max() - evaluations < 225)
        throw std::overflow_error(
            "Tensor quadrature evaluation counter overflows");
    Rectangle rectangle;
    rectangle.left = left;
    rectangle.right = right;
    rectangle.bottom = bottom;
    rectangle.top = top;
    TensorSums sums;
    for (std::size_t i = 0; i < 15; ++i) {
        const auto a = tensorNode(i);
        const Real u = (left + right) / 2 + (right - left) * a.coordinate / 2;
        for (std::size_t j = 0; j < 15; ++j) {
            const auto b = tensorNode(j);
            const Real v =
                (bottom + top) / 2 + (top - bottom) * b.coordinate / 2;
            const auto value = function(u, v);
            ++evaluations;
            accumulateTensor(sums, value, a, b);
        }
    }
    return finishTensorPanel(std::move(rectangle), sums);
}
inline void sumRectangles(const std::vector<Rectangle> &panels, Flat &values,
                          Flat &errors)
{
    if (panels.empty())
        throw std::invalid_argument("A tensor quadrature panel is required");
    const auto dimension = panels.front().integral.size();
    values.assign(dimension, 0);
    errors.assign(dimension, 0);
    Flat absolute(dimension, 0);
    for (const auto &panel: panels) {
        if (panel.integral.size() != dimension ||
            panel.error.size() != dimension)
            throw std::invalid_argument("Tensor panel dimensions differ");
        for (std::size_t k = 0; k < dimension; ++k) {
            values[k] += panel.integral[k];
            errors[k] += panel.error[k];
            absolute[k] += std::abs(panel.integral[k]);
        }
    }
    for (std::size_t k = 0; k < dimension; ++k) {
        errors[k] += 16 * std::numeric_limits<Real>::epsilon() *
                     Real(panels.size()) * absolute[k];
        quantumbridge::detail::finite(values[k]);
        quantumbridge::detail::finite(errors[k]);
    }
}
inline std::size_t worstRectangle(const std::vector<Rectangle> &panels,
                                  const Flat &values,
                                  const BridgeResidualOptions &options)
{
    std::size_t selected = 0;
    Real worst = -1;
    for (std::size_t i = 0; i < panels.size(); ++i) {
        const Real score =
            quantumbridge::detail::ratio(panels[i].error, values, options);
        if (std::isgreater(score, worst)) {
            selected = i;
            worst = score;
        }
    }
    return selected;
}
inline bool splitRectangleBounds(const Rectangle &original, Rectangle &first,
                                 Rectangle &second, bool splitFirst)
{
    first = original;
    second = original;
    if (splitFirst) {
        const Real middle =
            original.left + (original.right - original.left) / 2;
        if (!(original.left < middle && middle < original.right)) return false;
        first.right = middle;
        second.left = middle;
    } else {
        const Real middle =
            original.bottom + (original.top - original.bottom) / 2;
        if (!(original.bottom < middle && middle < original.top)) return false;
        first.top = middle;
        second.bottom = middle;
    }
    return true;
}
template <class Function>
bool refineRectangle(std::vector<Rectangle> &panels, std::size_t index,
                     const Function &function, std::size_t &evaluations,
                     const Flat &values, const BridgeResidualOptions &options)
{
    Rectangle first;
    Rectangle second;
    const auto &original = panels.at(index);
    const Real firstError =
        quantumbridge::detail::ratio(original.firstAxisError, values, options);
    const Real secondError =
        quantumbridge::detail::ratio(original.secondAxisError, values, options);
    const bool splitFirst = firstError >= secondError;
    if (!splitRectangleBounds(original, first, second, splitFirst))
        return false;
    auto left = rectanglePanel(first.left, first.right, first.bottom, first.top,
                               function, evaluations);
    auto right = rectanglePanel(second.left, second.right, second.bottom,
                                second.top, function, evaluations);
    panels[index] = std::move(left);
    panels.push_back(std::move(right));
    return true;
}
inline std::vector<Real> boundaryKnots(Real maximumRateTime)
{
    quantumbridge::detail::finite(maximumRateTime);
    if (std::isless(maximumRateTime, 0.L))
        throw std::invalid_argument("Nonnegative modal rate duration required");
    if (!std::isgreater(maximumRateTime, 16.L)) return {0.L, 1.L};
    const Real first = 1 / maximumRateTime;
    if (!(first > 0 && 1 - first < 1))
        throw std::overflow_error("Modal boundary layer is not representable");
    std::vector<Real> knots;
    knots.push_back(0);
    knots.push_back(.5L);
    knots.push_back(1);
    for (Real distance = first; distance < .5L; distance *= 4) {
        knots.push_back(distance);
        knots.push_back(1 - distance);
    }
    std::sort(knots.begin(), knots.end());
    knots.erase(std::unique(knots.begin(), knots.end()), knots.end());
    return knots;
}
template <class Function>
std::vector<Rectangle> initialRectangles(const Function &function,
                                         const BridgeResidualOptions &options,
                                         Real maximumRateTime,
                                         std::size_t &evaluations)
{
    const auto knots = boundaryKnots(maximumRateTime);
    const auto count = knots.size() - 1;
    if (count > options.maximumIntervals / count)
        throw std::overflow_error(
            "Modal boundary grid exceeds quadrature panel budget");
    std::vector<Rectangle> panels;
    panels.reserve(count * count);
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t j = 0; j < count; ++j) {
            panels.push_back(rectanglePanel(knots[i], knots[i + 1], knots[j],
                                            knots[j + 1], function,
                                            evaluations));
        }
    }
    return panels;
}
template <class Function>
Flat triangleQuadrature(const Function &function,
                        const BridgeResidualOptions &options, Flat &errors,
                        std::size_t &evaluations, std::size_t &intervals,
                        bool &converged, Real maximumRateTime)
{
    quantumbridge::detail::validateOptions(options);
    evaluations = 0;
    intervals = 0;
    converged = false;
    auto panels =
        initialRectangles(function, options, maximumRateTime, evaluations);
    Flat values;
    sumRectangles(panels, values, errors);
    while (std::isgreater(quantumbridge::detail::ratio(errors, values, options),
                          1.L) &&
           panels.size() < options.maximumIntervals) {
        const auto selected = worstRectangle(panels, values, options);
        if (!refineRectangle(panels, selected, function, evaluations, values,
                             options))
            break;
        sumRectangles(panels, values, errors);
    }
    intervals = panels.size();
    converged = quantumbridge::detail::ratio(errors, values, options) <= 1;
    return values;
}
}  // namespace quantumbridge::secondcumulantdetail
