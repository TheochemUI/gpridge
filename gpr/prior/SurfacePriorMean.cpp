// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "SurfacePriorMean.h"

#include <array>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../potentials/RgpotFactory.h"
#include "PriorPairFrame.h"
#include "rgpot/Potential.hpp"

namespace gpr {
namespace priors {
namespace {

class SumPriorMean final : public SurfacePriorMean {
public:
    SumPriorMean(std::shared_ptr<const SurfacePriorMean> left,
                 std::shared_ptr<const SurfacePriorMean> right)
        : left_(std::move(left)), right_(std::move(right))
    {
        if (!left_ || !right_) {
            throw std::invalid_argument("sum prior mean is missing a summand");
        }
    }

    [[nodiscard]] bool active() const noexcept override
    {
        return left_->active() || right_->active();
    }

    [[nodiscard]] bool fixesEnergyOrigin() const noexcept override
    {
        return left_->fixesEnergyOrigin() || right_->fixesEnergyOrigin();
    }

    void evaluate(const Eigen::Ref<const Eigen::VectorXd>& positions,
                  double& energy, Eigen::VectorXd& gradient) const override
    {
        double e_left = 0.0;
        double e_right = 0.0;
        Eigen::VectorXd g_left;
        Eigen::VectorXd g_right;
        left_->evaluate(positions, e_left, g_left);
        right_->evaluate(positions, e_right, g_right);
        if (g_left.size() != positions.size() ||
            g_right.size() != positions.size()) {
            throw std::invalid_argument("sum prior mean gradient disagrees");
        }
        energy = e_left + e_right;
        gradient = g_left + g_right;
    }

    [[nodiscard]] Eigen::VectorXd hessianVector(
        const Eigen::VectorXd& positions,
        const Eigen::VectorXd& direction) const override
    {
        return left_->hessianVector(positions, direction) +
               right_->hessianVector(positions, direction);
    }

private:
    std::shared_ptr<const SurfacePriorMean> left_;
    std::shared_ptr<const SurfacePriorMean> right_;
};

class ScaledPriorMean final : public SurfacePriorMean {
public:
    ScaledPriorMean(double scale, std::shared_ptr<const SurfacePriorMean> mean)
        : scale_(scale), mean_(std::move(mean))
    {
        if (!std::isfinite(scale_) || !mean_) {
            throw std::invalid_argument("scaled prior mean is invalid");
        }
    }

    [[nodiscard]] bool active() const noexcept override
    {
        return mean_->active();
    }

    [[nodiscard]] bool fixesEnergyOrigin() const noexcept override
    {
        return mean_->fixesEnergyOrigin();
    }

    void evaluate(const Eigen::Ref<const Eigen::VectorXd>& positions,
                  double& energy, Eigen::VectorXd& gradient) const override
    {
        double raw_energy = 0.0;
        Eigen::VectorXd raw_gradient;
        mean_->evaluate(positions, raw_energy, raw_gradient);
        energy = scale_ * raw_energy;
        gradient = scale_ * raw_gradient;
    }

    [[nodiscard]] Eigen::VectorXd hessianVector(
        const Eigen::VectorXd& positions,
        const Eigen::VectorXd& direction) const override
    {
        return scale_ * mean_->hessianVector(positions, direction);
    }

private:
    double scale_ = 1.0;
    std::shared_ptr<const SurfacePriorMean> mean_;
};

class PotentialWrapperSurface final : public SurfacePriorMean {
public:
    PotentialWrapperSurface(pot::PotentialWrapper wrapper, PriorPairFrame frame,
                            std::array<double, 9> cell, double scale,
                            bool fix_origin)
        : wrapper_(std::move(wrapper)),
          frame_(std::move(frame)),
          cell_(cell),
          scale_(scale),
          fix_origin_(fix_origin)
    {
        if (!std::isfinite(scale_)) {
            throw std::invalid_argument("prior surface scale must be finite");
        }
    }

    [[nodiscard]] bool active() const noexcept override
    {
        return frame_.coordinates() > 0 && std::isfinite(scale_);
    }

    [[nodiscard]] bool fixesEnergyOrigin() const noexcept override
    {
        return fix_origin_;
    }

    void evaluate(const Eigen::Ref<const Eigen::VectorXd>& positions,
                  double& energy, Eigen::VectorXd& gradient) const override
    {
        const Eigen::Index moving =
            static_cast<Eigen::Index>(frame_.moving_numbers.size());
        const Eigen::Index fixed =
            static_cast<Eigen::Index>(frame_.fixed_numbers.size());
        if (!active() || positions.size() != frame_.coordinates() ||
            !positions.allFinite()) {
            throw std::invalid_argument(
                "prior surface positions do not match the frame");
        }
        const Eigen::Index atoms = moving + fixed;
        std::vector<double> full_coords(static_cast<std::size_t>(3 * atoms),
                                        0.0);
        std::vector<int> types(static_cast<std::size_t>(atoms), 0);
        for (Eigen::Index i = 0; i < moving; ++i) {
            types[static_cast<std::size_t>(i)] =
                frame_.moving_numbers[static_cast<std::size_t>(i)];
            for (int axis = 0; axis < 3; ++axis) {
                full_coords[static_cast<std::size_t>(3 * i + axis)] =
                    positions[3 * i + axis];
            }
        }
        for (Eigen::Index k = 0; k < fixed; ++k) {
            const Eigen::Index row = moving + k;
            types[static_cast<std::size_t>(row)] =
                frame_.fixed_numbers[static_cast<std::size_t>(k)];
            for (int axis = 0; axis < 3; ++axis) {
                full_coords[static_cast<std::size_t>(3 * row + axis)] =
                    frame_.fixed_positions[static_cast<std::size_t>(k)](axis);
            }
        }

        std::vector<double> forces(static_cast<std::size_t>(3 * atoms), 0.0);
        double raw_energy = 0.0;
        {
            // The target oracle excludes baseline surfaces. Record them in
            // their own always-on counter while keeping that target count
            // unchanged.
            pot::recordPriorEvaluation();
            const pot::OracleEvaluationScope guard(0);
            std::lock_guard<std::mutex> lock(mutex_);
            wrapper_.force(static_cast<long>(atoms), full_coords.data(),
                           types.data(), forces.data(), &raw_energy, nullptr,
                           cell_.data());
        }
        if (!std::isfinite(raw_energy)) {
            throw std::runtime_error(
                "prior surface returned non-finite energy");
        }
        energy = scale_ * raw_energy;
        gradient.resize(positions.size());
        for (Eigen::Index i = 0; i < moving; ++i) {
            for (int axis = 0; axis < 3; ++axis) {
                const double f = forces[static_cast<std::size_t>(3 * i + axis)];
                if (!std::isfinite(f)) {
                    throw std::runtime_error(
                        "prior surface returned non-finite force");
                }
                gradient[3 * i + axis] = -scale_ * f;
            }
        }
    }

private:
    mutable pot::PotentialWrapper wrapper_;
    mutable std::mutex mutex_;
    PriorPairFrame frame_;
    std::array<double, 9> cell_{};
    double scale_ = 1.0;
    bool fix_origin_ = false;
};

std::array<double, 9> extractCell(const AtomsConfiguration& configuration)
{
    std::array<double, 9> cell{};
    for (std::size_t i = 0; i < 9; ++i)
        cell[i] = configuration.cell[i];
    return cell;
}

}  // namespace

PriorMeanExpr PriorMean::zero()
{
    return constant(0.0, true);
}

PriorMeanExpr PriorMean::constant(double value, bool fix_origin)
{
    return PriorMeanExpr(
        std::make_shared<ConstantPriorMean>(value, fix_origin));
}

PriorMeanExpr PriorMean::linear(Eigen::VectorXd slope, double intercept,
                                Eigen::VectorXd center, bool fix_origin)
{
    return PriorMeanExpr(std::make_shared<LinearPriorMean>(
        std::move(slope), intercept, std::move(center), fix_origin));
}

PriorMeanExpr PriorMean::custom(FunctionPriorMean::Evaluation evaluation,
                                bool fix_origin)
{
    return PriorMeanExpr(
        std::make_shared<FunctionPriorMean>(std::move(evaluation), fix_origin));
}

PriorMeanExpr PriorMean::rgpot(const std::string& backend,
                               const AtomsConfiguration& configuration,
                               double scale, bool fix_origin)
{
    pot::RgpotRequest request;
    request.potential = backend;
    return rgpot(request, configuration, scale, fix_origin);
}

PriorMeanExpr PriorMean::rgpot(const pot::RgpotRequest& request,
                               const AtomsConfiguration& configuration,
                               double scale, bool fix_origin)
{
    auto instance = pot::makeRgpotPotential(request);
    if (!instance) {
        throw std::invalid_argument("rgpot did not build a prior surface");
    }
    return rgpot(std::shared_ptr<::rgpot::PotentialBase>(std::move(instance)),
                 configuration, scale, fix_origin);
}

PriorMeanExpr PriorMean::rgpot(
    std::shared_ptr<::rgpot::PotentialBase> potential,
    const AtomsConfiguration& configuration, double scale, bool fix_origin)
{
    if (!potential) {
        throw std::invalid_argument("rgpot potential pointer is null");
    }
    return PriorMean::potential(
        pot::PotentialWrapper::from_rgpot(std::move(potential)), configuration,
        scale, fix_origin);
}

PriorMeanExpr PriorMean::potential(pot::PotentialWrapper wrapper,
                                   const AtomsConfiguration& configuration,
                                   double scale, bool fix_origin)
{
    PriorPairFrame frame(configuration);
    if (frame.coordinates() <= 0) {
        throw std::invalid_argument("prior surface has no moving atoms");
    }
    return PriorMeanExpr(std::make_shared<PotentialWrapperSurface>(
        std::move(wrapper), std::move(frame), extractCell(configuration), scale,
        fix_origin));
}

PriorMeanExpr operator+(const PriorMeanExpr& left, const PriorMeanExpr& right)
{
    if (!left || !right) {
        throw std::invalid_argument("prior mean sum is missing an operand");
    }
    return PriorMeanExpr(
        std::make_shared<SumPriorMean>(left.get(), right.get()));
}

PriorMeanExpr operator*(double scale, const PriorMeanExpr& mean)
{
    if (!mean) throw std::invalid_argument("scaled prior mean is empty");
    return PriorMeanExpr(std::make_shared<ScaledPriorMean>(scale, mean.get()));
}

PriorMeanExpr operator*(const PriorMeanExpr& mean, double scale)
{
    return scale * mean;
}

PriorMeanExpr operator-(const PriorMeanExpr& mean)
{
    return (-1.0) * mean;
}

PriorMeanExpr operator-(const PriorMeanExpr& left, const PriorMeanExpr& right)
{
    return left + (-right);
}

}  // namespace priors
}  // namespace gpr
