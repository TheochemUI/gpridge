// SPDX-License-Identifier: MIT
#include "CentralHessianColumns.h"

#include <cmath>
#include <set>
#include <stdexcept>

namespace gpr::quantum {
void evaluateCentralHessianColumns(
    const std::vector<Eigen::VectorXd>& centers,
    const std::vector<Eigen::Index>& columns, double step,
    const PathPotential& potential,
    const std::function<void(const CentralHessianColumnBatch&)>& retain)
{
    if (centers.empty() || columns.empty() || !(step > 0) ||
        !std::isfinite(step) || !retain ||
        (!potential.evaluate && !potential.evaluateBatch))
        throw std::invalid_argument(
            "Centers, columns, positive step, potential and retention callback "
            "required");
    const auto d = centers.front().size();
    if (!d) throw std::invalid_argument("Nonempty center coordinates required");
    for (const auto& center: centers)
        if (center.size() != d || !center.allFinite())
            throw std::invalid_argument("Matching finite centers required");
    std::set<Eigen::Index> unique;
    for (auto column: columns)
        if (column < 0 || column >= d || !unique.insert(column).second)
            throw std::invalid_argument(
                "Distinct in-range Hessian columns required");
    auto evaluate = [&](const std::vector<Eigen::VectorXd>& positions) {
        std::vector<PotentialEvaluation> values;
        if (potential.evaluateBatch)
            values = potential.evaluateBatch(positions);
        else
            for (const auto& point: positions)
                values.push_back(potential.evaluate(point));
        if (values.size() != positions.size())
            throw std::runtime_error("Hessian batch point count differs");
        for (const auto& value: values)
            if (!std::isfinite(value.energy) || value.gradient.size() != d ||
                !value.gradient.allFinite())
                throw std::runtime_error(
                    "Invalid physical value in Hessian batch");
        return values;
    };
    for (auto column: columns) {
        CentralHessianColumnBatch result;
        result.column = column;
        result.positivePositions = centers;
        result.negativePositions = centers;
        for (std::size_t j = 0; j < centers.size(); ++j) {
            result.positivePositions[j][column] += step;
            result.negativePositions[j][column] -= step;
            const double separation = result.positivePositions[j][column] -
                                      result.negativePositions[j][column];
            if (!(separation > 0) || !std::isfinite(separation) ||
                !result.positivePositions[j].allFinite() ||
                !result.negativePositions[j].allFinite())
                throw std::invalid_argument(
                    "Finite representable positive displacement separation "
                    "required");
            result.separations.push_back(separation);
        }
        result.positive = evaluate(result.positivePositions);
        result.negative = evaluate(result.negativePositions);
        for (std::size_t j = 0; j < centers.size(); ++j) {
            result.columns.emplace_back(
                (result.positive[j].gradient - result.negative[j].gradient) /
                result.separations[j]);
            if (!result.columns.back().allFinite())
                throw std::overflow_error("Nonfinite central Hessian column");
        }
        retain(result);
    }
}
}  // namespace gpr::quantum
