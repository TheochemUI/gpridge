// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace gpr::optim {

enum class SecantHessianMethod { BFGS, SR1, Bofill };

struct SecantHessianConfig {
    SecantHessianMethod method = SecantHessianMethod::Bofill;
    bool consistency_check = false;
    bool quadratic_prior_mean = false;
    bool seed_curvature = false;
    double consistency_relative_tolerance = 0.25;
    double finite_difference_step = 1.0e-3;

    [[nodiscard]] bool enabled() const noexcept
    {
        return consistency_check || quadratic_prior_mean || seed_curvature;
    }
};

struct SecantConsistency {
    bool available = false;
    bool trusted = false;
    double relative_error = std::numeric_limits<double>::infinity();
    Eigen::VectorXd direction;
};

/// Dense symmetric Hessian estimate carried by consecutive true gradients.
///
/// The first usable pair supplies the isotropic BFGS scale. SR1 and Bofill
/// start from zero, which is already a valid symmetric prior. Failed updates
/// are reported to the caller; methods are never substituted silently.
class SecantHessian {
public:
    explicit SecantHessian(
        SecantHessianMethod method = SecantHessianMethod::Bofill)
        : method_(method)
    {
    }

    void reset()
    {
        hessian_.resize(0, 0);
        previous_position_.resize(0);
        previous_gradient_.resize(0);
        last_step_.resize(0);
        last_gradient_change_.resize(0);
        measured_steps_.resize(0, 0);
        reference_energy_ = 0.0;
        has_reference_energy_ = false;
        pairs_ = 0;
    }

    [[nodiscard]] bool observe(const Eigen::VectorXd& position,
                               const Eigen::VectorXd& gradient)
    {
        if (position.size() == 0 || gradient.size() != position.size() ||
            !position.allFinite() || !gradient.allFinite())
            throw std::invalid_argument(
                "secant observation requires finite matching position and "
                "gradient");
        if (previous_position_.size() == 0) {
            previous_position_ = position;
            previous_gradient_ = gradient;
            hessian_ = Eigen::MatrixXd::Zero(position.size(), position.size());
            return false;
        }
        if (position.size() != previous_position_.size())
            throw std::invalid_argument("secant observation dimension changed");

        const Eigen::VectorXd step = position - previous_position_;
        const Eigen::VectorXd gradient_change = gradient - previous_gradient_;
        if (!(step.squaredNorm() > 0.0) || !step.allFinite() ||
            !gradient_change.allFinite())
            return false;

        Eigen::MatrixXd candidate = hessian_;
        if (method_ == SecantHessianMethod::BFGS && pairs_ == 0) {
            const double ss = step.squaredNorm();
            const double ys = gradient_change.dot(step);
            if (!bfgsCurvatureResolved(gradient_change, step, ys) ||
                !std::isfinite(ss))
                return false;
            candidate.diagonal().setConstant(ys / ss);
        }

        // A repeated secant relation is an accepted no-op.  Its resolution
        // is relative to the two competing Hessian actions: a dimensionless
        // absolute floor would classify small, exactly represented pairs by
        // their units.  Do not bypass BFGS's positive-curvature condition.
        const Eigen::VectorXd action = candidate * step;
        const Eigen::VectorXd residual = gradient_change - action;
        const double action_scale =
            std::max(gradient_change.norm(), action.norm());
        const double resolution =
            std::sqrt(std::numeric_limits<double>::epsilon()) * action_scale;
        const double ys = gradient_change.dot(step);
        if (pairs_ > 0 && residual.norm() <= resolution &&
            (method_ != SecantHessianMethod::BFGS ||
             (ys > 0.0 && std::isfinite(ys)))) {
            previous_position_ = position;
            previous_gradient_ = gradient;
            last_step_ = step;
            last_gradient_change_ = gradient_change;
            appendMeasuredStep(step);
            ++pairs_;
            return true;
        }

        const bool updated = update(candidate, method_, step, gradient_change);
        if (!updated || !candidate.allFinite()) return false;
        hessian_ = (0.5 * (candidate + candidate.transpose())).eval();
        previous_position_ = position;
        previous_gradient_ = gradient;
        last_step_ = step;
        last_gradient_change_ = gradient_change;
        appendMeasuredStep(step);
        ++pairs_;
        return true;
    }

    /// Observe a geometry together with its energy. The quadratic mean expands
    /// about the reference geometry, so the energy is kept only when this
    /// geometry becomes that reference: the first geometry, or an accepted
    /// pair. A refused pair leaves both the reference and its energy alone,
    /// and an accepted geometry whose energy is not finite leaves no
    /// reference energy rather than the previous geometry's.
    [[nodiscard]] bool observe(const Eigen::VectorXd& position,
                               const Eigen::VectorXd& gradient, double energy)
    {
        const bool first = previous_position_.size() == 0;
        const bool accepted = observe(position, gradient);
        if (accepted || first) noteEnergy(energy);
        return accepted;
    }

    /// Energy at the latest observed geometry. The quadratic mean expands
    /// about that point.
    void noteEnergy(double energy)
    {
        if (!std::isfinite(energy)) {
            has_reference_energy_ = false;
            return;
        }
        reference_energy_ = energy;
        has_reference_energy_ = true;
    }

    [[nodiscard]] bool hasReferenceEnergy() const noexcept
    {
        return has_reference_energy_;
    }

    [[nodiscard]] double referenceEnergy() const
    {
        if (!has_reference_energy_)
            throw std::logic_error(
                "quadratic secant mean requires a recorded reference energy");
        return reference_energy_;
    }

    [[nodiscard]] bool available() const noexcept
    {
        return pairs_ > 0 && hessian_.rows() > 0;
    }
    [[nodiscard]] std::size_t pairs() const noexcept
    {
        return pairs_;
    }
    [[nodiscard]] const Eigen::MatrixXd& hessian() const noexcept
    {
        return hessian_;
    }
    [[nodiscard]] const Eigen::VectorXd& referencePosition() const noexcept
    {
        return previous_position_;
    }
    [[nodiscard]] const Eigen::VectorXd& referenceGradient() const noexcept
    {
        return previous_gradient_;
    }
    [[nodiscard]] const Eigen::VectorXd& lastDirection() const noexcept
    {
        return last_step_;
    }
    /// Orthonormal basis of the span of every accepted step, one column per
    /// independent direction. Each step is
    /// reduced to a unit direction first, so neither its length nor the units
    /// of the Hessian it fed decide membership, and a direction within the
    /// square root of epsilon of the span adds nothing. It has at most one
    /// column per dimension however many pairs were accepted.
    [[nodiscard]] const Eigen::MatrixXd& measuredSteps() const noexcept
    {
        return measured_steps_;
    }

    [[nodiscard]] SecantConsistency consistency(
        const Eigen::VectorXd& posterior_action,
        double relative_tolerance) const
    {
        SecantConsistency result;
        if (!available() || last_step_.size() == 0 ||
            posterior_action.size() != last_step_.size() ||
            !posterior_action.allFinite() || !(relative_tolerance >= 0.0) ||
            !std::isfinite(relative_tolerance))
            return result;
        const double length = last_step_.norm();
        if (!(length > 0.0) || !std::isfinite(length)) return result;
        result.direction = last_step_ / length;
        const Eigen::VectorXd measured = last_gradient_change_ / length;
        const double scale = std::max({measured.norm(), posterior_action.norm(),
                                       std::numeric_limits<double>::min()});
        result.relative_error = (posterior_action - measured).norm() / scale;
        result.available = std::isfinite(result.relative_error);
        result.trusted =
            result.available && result.relative_error <= relative_tolerance;
        return result;
    }

    [[nodiscard]] double meanEnergy(const Eigen::VectorXd& position,
                                    double reference_energy) const
    {
        requireMeanPoint(position, reference_energy);
        const Eigen::VectorXd displacement = position - previous_position_;
        return reference_energy + previous_gradient_.dot(displacement) +
               0.5 * displacement.dot(hessian_ * displacement);
    }

    [[nodiscard]] Eigen::VectorXd meanGradient(
        const Eigen::VectorXd& position) const
    {
        requireMeanPoint(position, 0.0);
        return previous_gradient_ + hessian_ * (position - previous_position_);
    }

    /// Apply one named direct-Hessian update to caller-owned state.
    /// False means that method's own denominator/curvature condition failed.
    static bool update(Eigen::MatrixXd& matrix, SecantHessianMethod method,
                       const Eigen::VectorXd& step,
                       const Eigen::VectorXd& gradient_change)
    {
        if (matrix.rows() == 0 || matrix.rows() != matrix.cols() ||
            step.size() != matrix.rows() ||
            gradient_change.size() != matrix.rows() || !matrix.allFinite() ||
            !step.allFinite() || !gradient_change.allFinite())
            return false;
        switch (method) {
            case SecantHessianMethod::BFGS:
                return updateBfgs(matrix, step, gradient_change);
            case SecantHessianMethod::SR1:
                return updateSr1(matrix, step, gradient_change);
            case SecantHessianMethod::Bofill:
                return updateBofill(matrix, step, gradient_change);
        }
        return false;
    }

private:
    /// y.s > 0 only resolves positive curvature when it exceeds the rounding
    /// of the products that formed it. Cauchy-Schwarz bounds y.s by |y||s|, so
    /// the resolution is that product scaled by the square root of epsilon: it
    /// carries the units of y and s and does not reject a small step whose
    /// curvature is exact.
    static bool bfgsCurvatureResolved(const Eigen::VectorXd& gradient_change,
                                      const Eigen::VectorXd& step, double ys)
    {
        const double resolution =
            std::sqrt(std::numeric_limits<double>::epsilon()) *
            gradient_change.norm() * step.norm();
        return std::isfinite(ys) && ys > resolution;
    }

    void appendMeasuredStep(const Eigen::VectorXd& step)
    {
        const double length = step.norm();
        if (!(length > 0.0) || !std::isfinite(length)) return;
        if (measured_steps_.rows() != step.size())
            measured_steps_ = Eigen::MatrixXd(step.size(), 0);
        Eigen::VectorXd direction = step / length;
        // Two passes: one projection leaves a rounding residue that grows
        // with the basis size.
        for (int pass = 0; pass < 2; ++pass)
            direction -=
                measured_steps_ * (measured_steps_.transpose() * direction);
        const double outside = direction.norm();
        if (!(outside > std::sqrt(std::numeric_limits<double>::epsilon())))
            return;
        const Eigen::Index column = measured_steps_.cols();
        measured_steps_.conservativeResize(step.size(), column + 1);
        measured_steps_.col(column) = direction / outside;
    }
    static bool updateBfgs(Eigen::MatrixXd& matrix, const Eigen::VectorXd& step,
                           const Eigen::VectorXd& gradient_change)
    {
        const double ys = gradient_change.dot(step);
        const Eigen::VectorXd action = matrix * step;
        const double sBs = step.dot(action);
        if (!(ys > 0.0) || !(sBs > 0.0) || !std::isfinite(ys) ||
            !std::isfinite(sBs))
            return false;
        if (!bfgsCurvatureResolved(gradient_change, step, ys)) return false;
        const Eigen::MatrixXd candidate =
            matrix + gradient_change * gradient_change.transpose() / ys -
            action * action.transpose() / sBs;
        if (!candidate.allFinite()) return false;
        matrix = candidate;
        return true;
    }

    static bool updateSr1(Eigen::MatrixXd& matrix, const Eigen::VectorXd& step,
                          const Eigen::VectorXd& gradient_change)
    {
        const Eigen::VectorXd residual = gradient_change - matrix * step;
        const double denominator = residual.dot(step);
        const double resolution =
            std::sqrt(std::numeric_limits<double>::epsilon()) *
            residual.norm() * step.norm();
        if (!(std::abs(denominator) > resolution) ||
            !std::isfinite(denominator))
            return false;
        const Eigen::MatrixXd candidate =
            matrix + residual * residual.transpose() / denominator;
        if (!candidate.allFinite()) return false;
        matrix = candidate;
        return true;
    }

    // Murtagh-Sargent/Powell symmetric Broyden interpolation used by the
    // measured P-RFO walk in AtomicDimer.
    static bool updateBofill(Eigen::MatrixXd& matrix,
                             const Eigen::VectorXd& step,
                             const Eigen::VectorXd& gradient_change)
    {
        const Eigen::VectorXd residual = gradient_change - matrix * step;
        const double rs = residual.dot(step);
        const double ss = step.squaredNorm();
        const double rr = residual.squaredNorm();
        if (!(ss > 0.0) || !(rr > 0.0) || !std::isfinite(rs) ||
            !std::isfinite(ss) || !std::isfinite(rr))
            return false;
        const double phi = rs * rs / (rr * ss);
        Eigen::MatrixXd update =
            (1.0 - phi) *
            ((residual * step.transpose() + step * residual.transpose()) / ss -
             rs / (ss * ss) * step * step.transpose());
        if (std::abs(rs) > 0.0)
            update += phi * residual * residual.transpose() / rs;
        if (!update.allFinite()) return false;
        const Eigen::MatrixXd candidate =
            matrix + 0.5 * (update + update.transpose());
        if (!candidate.allFinite()) return false;
        matrix = candidate;
        return true;
    }

    void requireMeanPoint(const Eigen::VectorXd& position, double energy) const
    {
        if (!available() || position.size() != hessian_.rows() ||
            !position.allFinite() || !std::isfinite(energy))
            throw std::logic_error(
                "quadratic secant mean requires an available matching model");
    }

    SecantHessianMethod method_;
    Eigen::MatrixXd hessian_;
    Eigen::VectorXd previous_position_;
    Eigen::VectorXd previous_gradient_;
    Eigen::VectorXd last_step_;
    Eigen::VectorXd last_gradient_change_;
    Eigen::MatrixXd measured_steps_;
    double reference_energy_ = 0.0;
    bool has_reference_energy_ = false;
    std::size_t pairs_ = 0;
};

}  // namespace gpr::optim
