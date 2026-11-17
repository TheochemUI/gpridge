// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_ML_MAP_LBFGS_INL_
#define GPR_ML_MAP_LBFGS_INL_

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <deque>
#include <limits>
#include <type_traits>
#include <utility>

#include "../optimization/LBFGS.h"

namespace funcmin {

namespace detail {

template <typename ClassName, typename = void>
struct HasMapObjectiveValue : std::false_type { };

template <typename ClassName>
struct HasMapObjectiveValue<
    ClassName, std::void_t<decltype(std::declval<ClassName&>().evaluateEnergy(
                   std::declval<const Eigen::VectorXd&>(),
                   std::declval<const gpr::EigenMatrix&>(),
                   std::declval<const Eigen::VectorXd&>(),
                   std::declval<const Eigen::VectorXd&>()))>> : std::true_type {
};

template <typename ClassName, typename = void>
struct HasDirectionalCurvature : std::false_type { };

template <typename ClassName>
struct HasDirectionalCurvature<
    ClassName,
    std::void_t<
        decltype(std::declval<ClassName&>().evaluateDirectionalCurvature(
            std::declval<const Eigen::VectorXd&>(),
            std::declval<const gpr::EigenMatrix&>(),
            std::declval<const Eigen::VectorXd&>(),
            std::declval<const Eigen::VectorXd&>(), std::declval<double&>()))>>
    : std::true_type { };

template <typename ClassName, typename = void>
struct HasGradientAfterEnergy : std::false_type { };

template <typename ClassName>
struct HasGradientAfterEnergy<
    ClassName,
    std::void_t<decltype(std::declval<ClassName&>().evaluateGradientAfterEnergy(
        std::declval<const Eigen::VectorXd&>(),
        std::declval<const gpr::EigenMatrix&>(),
        std::declval<const Eigen::VectorXd&>(),
        std::declval<const Eigen::VectorXd&>(),
        std::declval<Eigen::VectorXd&>()))>> : std::true_type { };

inline double sufficientDecreaseTolerance(double trial, double reference,
                                          double linear_term)
{
    if (!std::isfinite(trial) || !std::isfinite(reference) ||
        !std::isfinite(linear_term)) {
        return std::numeric_limits<double>::infinity();
    }
    const double scale = std::max(
        1.0, std::max(std::abs(trial),
                      std::max(std::abs(reference), std::abs(linear_term))));
    // Objective differences are resolved to rounding error in their values.
    return 4.0 * std::numeric_limits<double>::epsilon() * scale;
}

inline bool satisfiesSufficientDecrease(double trial, double reference,
                                        double linear_term)
{
    if (!std::isfinite(trial) || !std::isfinite(reference) ||
        !std::isfinite(linear_term)) {
        return false;
    }
    return trial - reference <=
           linear_term +
               sufficientDecreaseTolerance(trial, reference, linear_term);
}

}  // namespace detail

inline MapLBFGS::MapLBFGS() : failedOptim(false) { }

inline MapLBFGS::~MapLBFGS() { }

inline bool MapLBFGS::hasInverseHessianApproximation() const noexcept
{
    return inverse_hessian_approximation_valid_;
}

inline const Eigen::MatrixXd& MapLBFGS::inverseHessianApproximation()
    const noexcept
{
    return inverse_hessian_approximation_;
}

inline Eigen::VectorXd MapLBFGS::applyInverseHessianApproximation(
    const Eigen::VectorXd& gradient) const
{
    if (!inverse_hessian_approximation_valid_ ||
        inverse_hessian_approximation_.cols() != gradient.size()) {
        return Eigen::VectorXd{};
    }
    return inverse_hessian_approximation_ * gradient;
}

inline void MapLBFGS::clearInverseHessianApproximation() noexcept
{
    inverse_hessian_approximation_.resize(0, 0);
    inverse_hessian_approximation_valid_ = false;
}

inline void MapLBFGS::cacheInverseHessianApproximation(
    const std::deque<Eigen::VectorXd>& s_hist,
    const std::deque<Eigen::VectorXd>& y_hist,
    const std::deque<double>& rho_hist, double H0, Eigen::Index nparams)
{
    clearInverseHessianApproximation();
    if (nparams <= 0 || s_hist.empty() || s_hist.size() != y_hist.size() ||
        s_hist.size() != rho_hist.size() || !(H0 > 0.0) || !std::isfinite(H0)) {
        return;
    }

    Eigen::MatrixXd H_inverse(nparams, nparams);
    for (Eigen::Index col = 0; col < nparams; ++col) {
        Eigen::VectorXd basis = Eigen::VectorXd::Zero(nparams);
        basis(col) = 1.0;
        H_inverse.col(col) =
            -gpr::optim::twoLoopRecursion(s_hist, y_hist, rho_hist, basis, H0);
    }
    if (!H_inverse.allFinite()) return;

    H_inverse = 0.5 * (H_inverse + H_inverse.transpose().eval());
    Eigen::LLT<Eigen::MatrixXd> llt(H_inverse);
    if (llt.info() != Eigen::Success) return;

    inverse_hessian_approximation_ = std::move(H_inverse);
    inverse_hessian_approximation_valid_ =
        inverse_hessian_approximation_.rows() == nparams;
}

template <typename ClassName, typename FuncName>
void MapLBFGS::optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                        const Eigen::VectorXd& y, Eigen::VectorXd& w,
                        FuncName func_to_min, ClassName& holder,
                        double current_barrier_strength,
                        const Eigen::VectorXd& lengthscale_rho0,
                        const MapObjectiveConfig* objective_config)
{
    this->failedOptim = false;
    clearInverseHessianApproximation();
    gpr::io::LogManager log_man;
    const Eigen::Index nparams = w.size();
    if (nparams == 0 || !w.allFinite()) {
        this->failedOptim = true;
        return;
    }

    const MapObjectiveConfig map_cfg =
        objective_config != nullptr
            ? *objective_config
            : makeMapObjectiveConfig(x, y, w, current_barrier_strength,
                                     lengthscale_rho0, settings, false);

    auto apply_map_penalty = [&](const Eigen::VectorXd& w_current,
                                 double& energy, Eigen::VectorXd* gradient) {
        applyMapPenalty(w_current, map_cfg, energy, gradient);
        if (gradient != nullptr) projectMapGradient(map_cfg, *gradient);
    };

    auto apply_map_penalty_gradient = [&](const Eigen::VectorXd& w_current,
                                          Eigen::VectorXd& gradient) {
        const bool valid =
            applyMapPenaltyGradient(w_current, map_cfg, gradient);
        projectMapGradient(map_cfg, gradient);
        return valid && gradient.allFinite();
    };

    auto evaluate_penalized = [&](const Eigen::VectorXd& w_current,
                                  double& energy, Eigen::VectorXd& gradient) {
        if (!mapParametersInDomain(w_current, map_cfg)) {
            energy = std::numeric_limits<double>::infinity();
            gradient = Eigen::VectorXd::Zero(w_current.size());
            return;
        }
        gpr::EnergyAndGradient eg_wrapper(energy, gradient);
        (holder.*func_to_min)(w_current, x, x_ind, y, eg_wrapper);

        if (gradient.size() != w_current.size()) {
            gradient = Eigen::VectorXd::Zero(w_current.size());
            energy = std::numeric_limits<double>::infinity();
            return;
        }
        if (!std::isfinite(energy)) {
            gradient.setZero();
            return;
        }

        apply_map_penalty(w_current, energy, &gradient);
    };

    auto evaluate_penalized_energy = [&](const Eigen::VectorXd& w_current,
                                         double& energy) {
        if (!mapParametersInDomain(w_current, map_cfg)) {
            energy = std::numeric_limits<double>::infinity();
            return;
        }
        if constexpr (detail::HasMapObjectiveValue<ClassName>::value) {
            energy = holder.evaluateEnergy(w_current, x, x_ind, y);
            if (!std::isfinite(energy)) {
                return;
            }
            apply_map_penalty(w_current, energy, nullptr);
        } else {
            Eigen::VectorXd gradient(w_current.size());
            evaluate_penalized(w_current, energy, gradient);
        }
    };

    auto invalid_state = [](double energy, const Eigen::VectorXd& gradient) {
        return !std::isfinite(energy) || gradient.size() == 0 ||
               !gradient.allFinite();
    };
    auto gradient_stationary = [](const Eigen::VectorXd& gradient) {
        if (gradient.size() == 0 || !gradient.allFinite()) return false;
        return gradient.lpNorm<Eigen::Infinity>() <= std::sqrt(DBL_EPSILON);
    };

    double f = 0.0;
    Eigen::VectorXd grad(nparams);
    if (settings.common.stop_requested &&
        settings.common.stop_requested()) {
        this->failedOptim = true;
        return;
    }
    evaluate_penalized(w, f, grad);
    if (invalid_state(f, grad)) {
        this->failedOptim = true;
        return;
    }
    if (gradient_stationary(grad)) {
        this->failedOptim = false;
        return;
    }

    std::deque<Eigen::VectorXd> s_hist;
    std::deque<Eigen::VectorXd> y_hist;
    std::deque<double> rho_hist;
    constexpr std::size_t max_history = 8;
    double H0 = 1.0;
    constexpr double armijo = 1.0e-4;
    constexpr int max_line_search = 24;
    constexpr double max_step_norm = 3.0;

    bool accepted_any = false;
    Eigen::VectorXd best_w = w;
    double best_f = f;
    double objective_min = f;
    double objective_max = f;
    std::deque<double> f_ref_hist;
    f_ref_hist.push_back(f);

    for (gpr::Index_t iter = 0;
         settings.common.max_iter == 0 || iter < settings.common.max_iter;
         ++iter) {
        if (settings.common.stop_requested &&
            settings.common.stop_requested()) {
            w = best_w;
            this->failedOptim = true;
            return;
        }
        if (settings.common.report_level >= 1) {
            log_man << " MAP-LBFGS iteration: " << iter << "\n";
        }

        Eigen::VectorXd direction;
        if (s_hist.empty()) {
            direction = -H0 * grad;
        } else {
            direction = gpr::optim::twoLoopRecursion(s_hist, y_hist, rho_hist,
                                                     grad, H0);
        }
        if (direction.size() != nparams || !direction.allFinite() ||
            !(grad.dot(direction) < 0.0)) {
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            direction = -H0 * grad;
        }

        const double direction_norm = direction.norm();
        if (!(direction_norm > 0.0) || !std::isfinite(direction_norm)) {
            this->failedOptim = !accepted_any;
            w = best_w;
            if (!this->failedOptim) {
                cacheInverseHessianApproximation(s_hist, y_hist, rho_hist, H0,
                                                 nparams);
            }
            return;
        }
        if (direction_norm > max_step_norm) {
            direction *= max_step_norm / direction_norm;
        }

        const double slope = grad.dot(direction);
        if (!(slope < 0.0) || !std::isfinite(slope)) {
            this->failedOptim = !accepted_any;
            w = best_w;
            if (!this->failedOptim) {
                cacheInverseHessianApproximation(s_hist, y_hist, rho_hist, H0,
                                                 nparams);
            }
            return;
        }

        // GLL/Zhang-Hager nonmonotone Armijo (doi:10.1137/0723046,
        // doi:10.1137/S1052623403428208) uses the maximum finite objective
        // over the active L-BFGS window. A one-value window is ordinary Armijo.
        double line_search_reference = f;
        for (const double value: f_ref_hist) {
            if (std::isfinite(value)) {
                line_search_reference = std::max(line_search_reference, value);
            }
        }

        Eigen::VectorXd accepted_w = w;
        Eigen::VectorXd accepted_grad = grad;
        double accepted_f = f;
        bool accepted = false;
        double alpha = 1.0;
        if constexpr (detail::HasDirectionalCurvature<ClassName>::value) {
            double directional_curvature = 0.0;
            if (holder.evaluateDirectionalCurvature(x_ind, x, y, direction,
                                                    directional_curvature) &&
                directional_curvature > 0.0 &&
                std::isfinite(directional_curvature)) {
                const double rayleigh_alpha = -slope / directional_curvature;
                if (rayleigh_alpha > 0.0 && std::isfinite(rayleigh_alpha)) {
                    alpha = std::min(alpha, rayleigh_alpha);
                }
            }
        }
        for (int ls = 0; ls < max_line_search; ++ls) {
            if (settings.common.stop_requested &&
                settings.common.stop_requested()) {
                w = best_w;
                this->failedOptim = true;
                return;
            }
            Eigen::VectorXd candidate = w + alpha * direction;
            double trial_f = 0.0;
            Eigen::VectorXd trial_grad(nparams);
            const double armijo_term = armijo * alpha * slope;
            if constexpr (detail::HasMapObjectiveValue<ClassName>::value) {
                if constexpr (detail::HasGradientAfterEnergy<
                                  ClassName>::value) {
                    evaluate_penalized_energy(candidate, trial_f);
                    if (detail::satisfiesSufficientDecrease(
                            trial_f, line_search_reference, armijo_term)) {
                        bool have_trial_gradient =
                            holder.evaluateGradientAfterEnergy(
                                candidate, x, x_ind, y, trial_grad) &&
                            apply_map_penalty_gradient(candidate, trial_grad);
                        if (!have_trial_gradient) {
                            evaluate_penalized(candidate, trial_f, trial_grad);
                        }
                        if (!invalid_state(trial_f, trial_grad) &&
                            detail::satisfiesSufficientDecrease(
                                trial_f, line_search_reference, armijo_term)) {
                            accepted_w = std::move(candidate);
                            accepted_grad = std::move(trial_grad);
                            accepted_f = trial_f;
                            accepted = true;
                            break;
                        }
                    }
                } else {
                    if (ls == 0) {
                        evaluate_penalized(candidate, trial_f, trial_grad);
                        if (!invalid_state(trial_f, trial_grad) &&
                            detail::satisfiesSufficientDecrease(
                                trial_f, line_search_reference, armijo_term)) {
                            accepted_w = std::move(candidate);
                            accepted_grad = std::move(trial_grad);
                            accepted_f = trial_f;
                            accepted = true;
                            break;
                        }
                    } else {
                        evaluate_penalized_energy(candidate, trial_f);
                        if (detail::satisfiesSufficientDecrease(
                                trial_f, line_search_reference, armijo_term)) {
                            evaluate_penalized(candidate, trial_f, trial_grad);
                            if (!invalid_state(trial_f, trial_grad) &&
                                detail::satisfiesSufficientDecrease(
                                    trial_f, line_search_reference,
                                    armijo_term)) {
                                accepted_w = std::move(candidate);
                                accepted_grad = std::move(trial_grad);
                                accepted_f = trial_f;
                                accepted = true;
                                break;
                            }
                        }
                    }
                }
            } else {
                evaluate_penalized(candidate, trial_f, trial_grad);
                if (!invalid_state(trial_f, trial_grad) &&
                    detail::satisfiesSufficientDecrease(
                        trial_f, line_search_reference, armijo_term)) {
                    accepted_w = std::move(candidate);
                    accepted_grad = std::move(trial_grad);
                    accepted_f = trial_f;
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }

        if (!accepted) {
            this->failedOptim = !accepted_any;
            w = best_w;
            if (!this->failedOptim) {
                cacheInverseHessianApproximation(s_hist, y_hist, rho_hist, H0,
                                                 nparams);
            }
            return;
        }

        accepted_any = true;
        const Eigen::VectorXd step = accepted_w - w;
        const Eigen::VectorXd y_update = accepted_grad - grad;
        const double sy = step.dot(y_update);
        const double scale = step.norm() * y_update.norm();
        if (std::isfinite(sy) && std::isfinite(scale) &&
            sy > 1.0e-10 * std::max(1.0, scale)) {
            H0 = gpr::optim::barzilaiBorweinInverseScale(step, y_update, H0);
            s_hist.push_back(step);
            y_hist.push_back(y_update);
            rho_hist.push_back(1.0 / sy);
            while (s_hist.size() > max_history) {
                s_hist.pop_front();
                y_hist.pop_front();
                rho_hist.pop_front();
            }
        } else {
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
        }

        const double f_old = f;
        w = accepted_w;
        grad = accepted_grad;
        f = accepted_f;
        objective_min = std::min(objective_min, f);
        objective_max = std::max(objective_max, f);
        f_ref_hist.push_back(f);
        while (f_ref_hist.size() > max_history) {
            f_ref_hist.pop_front();
        }
        if (f < best_f) {
            best_f = f;
            best_w = w;
        }

        const double step_tol =
            settings.common.tolerance_sol * (1.0 + w.norm());
        // The observed objective range is independent of its additive zero.
        const double func_tol = settings.common.tolerance_func *
                                (1.0 + (objective_max - objective_min));
        if (step.norm() <= step_tol ||
            (std::isfinite(f_old) && std::isfinite(f) &&
             std::fabs(f_old - f) <= func_tol) ||
            gradient_stationary(grad)) {
            this->failedOptim = false;
            cacheInverseHessianApproximation(s_hist, y_hist, rho_hist, H0,
                                             nparams);
            return;
        }
    }

    w = best_w;
    this->failedOptim = !accepted_any;
    if (!this->failedOptim) {
        cacheInverseHessianApproximation(s_hist, y_hist, rho_hist, H0, nparams);
    }
    if (settings.common.report_level >= 1 && this->failedOptim) {
        log_man << " MAP-LBFGS stopped without an accepted step.\n";
    }
}

inline void MapLBFGS::setAlgorithmSettings(
    const gpr::ScgOptimizationSettings& _settings)
{
    settings = _settings;
}

}  // namespace funcmin

#endif  // GPR_ML_MAP_LBFGS_INL_
