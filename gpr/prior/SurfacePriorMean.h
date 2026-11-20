// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Residual prior mean operators: the GP trains on y - m(x) and adds m(x*) back
// at prediction. Constant and linear means carry exact zero Hessians; smooth
// nonlinear or canonical rgpot surfaces supply energy and Cartesian gradient
// and evaluate Hessian-vector products by normalized central differences when
// no analytical second derivative is exposed by the surface.

#ifndef GPR_PRIOR_SURFACE_PRIOR_MEAN_H_
#define GPR_PRIOR_SURFACE_PRIOR_MEAN_H_

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "../../structures/Structures.h"
#include "../potentials/PotentialWrapper.h"

namespace rgpot {
class PotentialBase;
}

namespace pot {
struct RgpotRequest;
}

namespace gpr {
namespace priors {

class SurfacePriorMean {
public:
    virtual ~SurfacePriorMean() = default;

    [[nodiscard]] virtual bool active() const noexcept = 0;

    /// True when the prior mean explicitly specifies the absolute energy
    /// origin, suppressing sample-mean centering of residual training energies.
    [[nodiscard]] virtual bool fixesEnergyOrigin() const noexcept
    {
        return false;
    }

    virtual void evaluate(const Eigen::Ref<const Eigen::VectorXd>& positions,
                          double& energy, Eigen::VectorXd& gradient) const = 0;

    /// Normalized central difference of evaluate's gradient along direction.
    /// Step size h = cbrt(eps) * max(1, ||x||_inf) balances O(h^2) truncation
    /// against O(eps / h) IEEE-754 roundoff and preserves exact homogeneity
    /// in ||direction||.
    [[nodiscard]] virtual Eigen::VectorXd hessianVector(
        const Eigen::VectorXd& positions,
        const Eigen::VectorXd& direction) const
    {
        if (positions.size() != direction.size() || !positions.allFinite() ||
            !direction.allFinite()) {
            throw std::invalid_argument("prior Hessian direction disagrees");
        }
        const double norm = direction.norm();
        if (norm == 0.0) return Eigen::VectorXd::Zero(positions.size());
        const Eigen::VectorXd unit = direction / norm;
        const double coord_scale =
            positions.size() > 0 ? positions.cwiseAbs().maxCoeff() : 1.0;
        const double step = std::cbrt(std::numeric_limits<double>::epsilon()) *
                            std::max(1.0, coord_scale);
        double energy_plus = 0.0;
        double energy_minus = 0.0;
        Eigen::VectorXd gradient_plus;
        Eigen::VectorXd gradient_minus;
        evaluate(positions + step * unit, energy_plus, gradient_plus);
        evaluate(positions - step * unit, energy_minus, gradient_minus);
        if (gradient_plus.size() != positions.size() ||
            gradient_minus.size() != positions.size()) {
            throw std::invalid_argument("prior gradient has the wrong length");
        }
        return norm * (gradient_plus - gradient_minus) / (2.0 * step);
    }

    void subtractFromTargets(const Coord& positions, Eigen::Index energy_count,
                             Eigen::VectorXd& targets) const
    {
        if (!active() || positions.rows() != energy_count) return;
        const Eigen::Index required =
            energy_count + positions.rows() * positions.cols();
        if (targets.size() < required) return;
        for (Eigen::Index row = 0; row < positions.rows(); ++row) {
            double energy = 0.0;
            Eigen::VectorXd gradient;
            evaluate(positions.row(row).transpose(), energy, gradient);
            if (gradient.size() != positions.cols()) {
                throw std::invalid_argument(
                    "prior gradient disagrees with training dimension");
            }
            targets(row) -= energy;
            for (Eigen::Index component = 0; component < gradient.size();
                 ++component) {
                const Eigen::Index target_index =
                    energy_count + row + component * positions.rows();
                targets(target_index) -= gradient(component);
            }
        }
    }

    void addToObservation(Observation& observation) const
    {
        if (!active() || observation.E.rows() != observation.R.rows() ||
            observation.G.rows() != observation.R.rows() ||
            observation.G.cols() != observation.R.cols() ||
            observation.E.cols() < 1) {
            return;
        }
        for (Eigen::Index row = 0; row < observation.R.rows(); ++row) {
            double energy = 0.0;
            Eigen::VectorXd gradient;
            evaluate(observation.R.row(row).transpose(), energy, gradient);
            if (gradient.size() != observation.R.cols()) return;
            observation.E(row, 0) += energy;
            observation.G.row(row) += gradient.transpose();
        }
    }
};

class ConstantPriorMean final : public SurfacePriorMean {
public:
    explicit ConstantPriorMean(double value, bool fix_origin = true)
        : value_(value), fix_origin_(fix_origin)
    {
        if (!std::isfinite(value_)) {
            throw std::invalid_argument("constant prior mean must be finite");
        }
    }

    [[nodiscard]] bool active() const noexcept override
    {
        return true;
    }

    [[nodiscard]] bool fixesEnergyOrigin() const noexcept override
    {
        return fix_origin_;
    }

    void evaluate(const Eigen::Ref<const Eigen::VectorXd>& positions,
                  double& energy, Eigen::VectorXd& gradient) const override
    {
        if (!positions.allFinite()) {
            throw std::invalid_argument(
                "constant prior mean positions must be finite");
        }
        energy = value_;
        gradient = Eigen::VectorXd::Zero(positions.size());
    }

    [[nodiscard]] Eigen::VectorXd hessianVector(
        const Eigen::VectorXd& positions,
        const Eigen::VectorXd& direction) const override
    {
        if (positions.size() != direction.size() || !positions.allFinite() ||
            !direction.allFinite()) {
            throw std::invalid_argument("prior Hessian direction disagrees");
        }
        return Eigen::VectorXd::Zero(positions.size());
    }

private:
    double value_ = 0.0;
    bool fix_origin_ = true;
};

class LinearPriorMean final : public SurfacePriorMean {
public:
    LinearPriorMean(Eigen::VectorXd slope, double intercept = 0.0,
                    Eigen::VectorXd center = {}, bool fix_origin = true)
        : slope_(std::move(slope)),
          intercept_(intercept),
          center_(std::move(center)),
          fix_origin_(fix_origin)
    {
        if (slope_.size() == 0 || !slope_.allFinite() ||
            !std::isfinite(intercept_)) {
            throw std::invalid_argument("linear prior mean parameters invalid");
        }
        if (center_.size() > 0 &&
            (center_.size() != slope_.size() || !center_.allFinite())) {
            throw std::invalid_argument(
                "linear prior mean center disagrees with slope");
        }
    }

    [[nodiscard]] bool active() const noexcept override
    {
        return true;
    }

    [[nodiscard]] bool fixesEnergyOrigin() const noexcept override
    {
        return fix_origin_;
    }

    void evaluate(const Eigen::Ref<const Eigen::VectorXd>& positions,
                  double& energy, Eigen::VectorXd& gradient) const override
    {
        if (positions.size() != slope_.size() || !positions.allFinite()) {
            throw std::invalid_argument(
                "linear prior mean positions disagree with slope");
        }
        if (center_.size() > 0) {
            energy = intercept_ + slope_.dot(positions - center_);
        } else {
            energy = intercept_ + slope_.dot(positions);
        }
        gradient = slope_;
    }

    [[nodiscard]] Eigen::VectorXd hessianVector(
        const Eigen::VectorXd& positions,
        const Eigen::VectorXd& direction) const override
    {
        if (positions.size() != slope_.size() ||
            positions.size() != direction.size() || !positions.allFinite() ||
            !direction.allFinite()) {
            throw std::invalid_argument("prior Hessian direction disagrees");
        }
        return Eigen::VectorXd::Zero(positions.size());
    }

private:
    Eigen::VectorXd slope_;
    double intercept_ = 0.0;
    Eigen::VectorXd center_;
    bool fix_origin_ = true;
};

class FunctionPriorMean final : public SurfacePriorMean {
public:
    using Evaluation = std::function<void(
        const Eigen::Ref<const Eigen::VectorXd>&, double&, Eigen::VectorXd&)>;

    explicit FunctionPriorMean(Evaluation evaluation, bool fix_origin = false)
        : evaluation_(std::move(evaluation)), fix_origin_(fix_origin)
    {
        if (!evaluation_) {
            throw std::invalid_argument("prior mean evaluation is empty");
        }
    }

    [[nodiscard]] bool active() const noexcept override
    {
        return true;
    }

    [[nodiscard]] bool fixesEnergyOrigin() const noexcept override
    {
        return fix_origin_;
    }

    void evaluate(const Eigen::Ref<const Eigen::VectorXd>& positions,
                  double& energy, Eigen::VectorXd& gradient) const override
    {
        evaluation_(positions, energy, gradient);
    }

private:
    Evaluation evaluation_;
    bool fix_origin_ = false;
};

/// Operator wrapper supporting linear combinations of SurfacePriorMean terms.
class PriorMeanExpr {
public:
    PriorMeanExpr() = default;
    explicit PriorMeanExpr(std::shared_ptr<const SurfacePriorMean> mean)
        : mean_(std::move(mean))
    {
    }

    [[nodiscard]] explicit operator bool() const noexcept
    {
        return static_cast<bool>(mean_);
    }
    [[nodiscard]] const std::shared_ptr<const SurfacePriorMean>& get()
        const noexcept
    {
        return mean_;
    }

private:
    std::shared_ptr<const SurfacePriorMean> mean_;
};

struct PriorMean {
    [[nodiscard]] static PriorMeanExpr zero();
    [[nodiscard]] static PriorMeanExpr constant(double value,
                                                bool fix_origin = true);
    [[nodiscard]] static PriorMeanExpr linear(Eigen::VectorXd slope,
                                              double intercept = 0.0,
                                              Eigen::VectorXd center = {},
                                              bool fix_origin = true);
    [[nodiscard]] static PriorMeanExpr custom(
        FunctionPriorMean::Evaluation evaluation, bool fix_origin = false);
    [[nodiscard]] static PriorMeanExpr rgpot(
        const std::string& backend, const AtomsConfiguration& configuration,
        double scale = 1.0, bool fix_origin = false);
    [[nodiscard]] static PriorMeanExpr rgpot(
        const pot::RgpotRequest& request,
        const AtomsConfiguration& configuration, double scale = 1.0,
        bool fix_origin = false);
    [[nodiscard]] static PriorMeanExpr rgpot(
        std::shared_ptr<rgpot::PotentialBase> potential,
        const AtomsConfiguration& configuration, double scale = 1.0,
        bool fix_origin = false);
    [[nodiscard]] static PriorMeanExpr potential(
        pot::PotentialWrapper wrapper, const AtomsConfiguration& configuration,
        double scale = 1.0, bool fix_origin = false);
};

[[nodiscard]] PriorMeanExpr operator+(const PriorMeanExpr& left,
                                      const PriorMeanExpr& right);
[[nodiscard]] PriorMeanExpr operator*(double scale, const PriorMeanExpr& mean);
[[nodiscard]] PriorMeanExpr operator*(const PriorMeanExpr& mean, double scale);
[[nodiscard]] PriorMeanExpr operator-(const PriorMeanExpr& mean);
[[nodiscard]] PriorMeanExpr operator-(const PriorMeanExpr& left,
                                      const PriorMeanExpr& right);

}  // namespace priors
}  // namespace gpr

#endif  // GPR_PRIOR_SURFACE_PRIOR_MEAN_H_
