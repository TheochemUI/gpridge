// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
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
struct HasMapEnergyOnly : std::false_type { };

template <typename ClassName>
struct HasMapEnergyOnly<
    ClassName,
    std::void_t<decltype(std::declval<ClassName&>().evaluateEnergy(
        std::declval<const Eigen::VectorXd&>(),
        std::declval<const gpr::EigenMatrix&>(),
        std::declval<const Eigen::VectorXd&>(),
        std::declval<const Eigen::VectorXd&>()))>> : std::true_type { };

template <typename ClassName, typename = void>
struct HasDirectionalCurvature : std::false_type { };

template <typename ClassName>
struct HasDirectionalCurvature<
    ClassName,
    std::void_t<decltype(std::declval<ClassName&>().evaluateDirectionalCurvature(
        std::declval<const Eigen::VectorXd&>(),
        std::declval<const gpr::EigenMatrix&>(),
        std::declval<const Eigen::VectorXd&>(),
        std::declval<const Eigen::VectorXd&>(),
        std::declval<double&>()))>> : std::true_type { };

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
    const double scale =
        std::max(1.0, std::max(std::abs(trial),
                               std::max(std::abs(reference),
                                        std::abs(linear_term))));
    return std::sqrt(std::numeric_limits<double>::epsilon()) * scale;
}

inline bool satisfiesSufficientDecrease(double trial, double reference,
                                        double linear_term)
{
    if (!std::isfinite(trial) || !std::isfinite(reference) ||
        !std::isfinite(linear_term)) {
        return false;
    }
    const double rhs = reference + linear_term;
    return trial <= rhs + sufficientDecreaseTolerance(trial, reference,
                                                      linear_term);
}

}  // namespace detail

inline MapLBFGS::MapLBFGS() : failedOptim(false) { }

inline MapLBFGS::~MapLBFGS() { }

inline bool MapLBFGS::hasInverseHessianApproximation() const noexcept
{
    return inverse_hessian_approximation_valid_;
}

inline const Eigen::MatrixXd&
MapLBFGS::inverseHessianApproximation() const noexcept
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
        s_hist.size() != rho_hist.size() || !(H0 > 0.0) ||
        !std::isfinite(H0)) {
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
void MapLBFGS::optimize(const gpr::EigenMatrix& x,
                        const Eigen::VectorXd& x_ind,
                        const Eigen::VectorXd& y, Eigen::VectorXd& w,
                        FuncName func_to_min, ClassName& holder,
                        double current_barrier_strength)
{
    this->failedOptim = false;
    clearInverseHessianApproximation();
    gpr::io::LogManager log_man;
    const Eigen::Index nparams = w.size();
    if (nparams == 0 || !w.allFinite()) {
        this->failedOptim = true;
        return;
    }

    const bool use_magn_ceiling = y.size() > 0;
    double y_var = 0.0;
    if (use_magn_ceiling) {
        const double y_mean = y.mean();
        y_var = (y.array() - y_mean).square().mean();
    }
    const double signal_variance = use_magn_ceiling ? std::max(y_var, 1e-6)
                                                    : 1.0;
    const double max_log_magnSigma2 =
        std::max(std::log(2.0), std::log(100.0 * signal_variance));
    const double barrier_strength = std::min(current_barrier_strength, 0.5);
    const double bayes_prior_weight = barrier_strength;
    const double half_cauchy_A_sq = 2.0 * signal_variance;
    constexpr double student_t_nu = 4.0;
    constexpr double student_t_sigma_sq = 1.0;
    constexpr double student_t_norm = 0.5 * (student_t_nu + 1.0);

    auto apply_map_penalty = [&](const Eigen::VectorXd& w_current,
                                 double& energy,
                                 Eigen::VectorXd* gradient) {
        if (!std::isfinite(energy)) {
            if (gradient != nullptr) gradient->setZero();
            return;
        }

        const double sigma_m_sq = std::exp(w_current(0));
        const double denom = half_cauchy_A_sq + sigma_m_sq;
        if (denom > 0.0) {
            energy += bayes_prior_weight *
                      (std::log1p(sigma_m_sq / half_cauchy_A_sq) -
                       0.5 * w_current(0));
            if (gradient != nullptr) {
                (*gradient)(0) += bayes_prior_weight *
                                  (sigma_m_sq / denom - 0.5);
            }
        }

        for (Eigen::Index i = 1; i < w_current.size(); ++i) {
            const double ell_sq = std::exp(2.0 * w_current(i));
            const double denom_ls = student_t_nu * student_t_sigma_sq + ell_sq;
            if (denom_ls > 0.0) {
                energy += bayes_prior_weight *
                          (student_t_norm *
                               std::log1p(
                                   ell_sq /
                                   (student_t_nu * student_t_sigma_sq)) -
                           w_current(i));
                if (gradient != nullptr) {
                    (*gradient)(i) +=
                        bayes_prior_weight *
                        ((2.0 * student_t_norm) * ell_sq / denom_ls - 1.0);
                }
            }
        }

        if (use_magn_ceiling) {
            const double boundary_gap = max_log_magnSigma2 - w_current(0);
            double* grad0 = gradient != nullptr ? &(*gradient)(0) : nullptr;
            if (!detail::addLogBarrierPenalty(boundary_gap, -1.0,
                                              barrier_strength, energy,
                                              grad0)) {
                energy = std::numeric_limits<double>::infinity();
            }
        }

        if (!std::isfinite(energy)) return;

        if (settings.use_tail_lower_barrier && w_current.size() > 1) {
            for (Eigen::Index i = 1; i < w_current.size(); ++i) {
                const double gap =
                    w_current(i) - settings.tail_lower_barrier;
                double* gradi = gradient != nullptr ? &(*gradient)(i) : nullptr;
                if (!detail::addLogBarrierPenalty(gap, 1.0, barrier_strength,
                                                  energy, gradi)) {
                    energy = std::numeric_limits<double>::infinity();
                    if (gradient != nullptr) gradient->setZero();
                    return;
                }
            }
        }
    };

    auto apply_map_penalty_gradient = [&](const Eigen::VectorXd& w_current,
                                          Eigen::VectorXd& gradient) {
        if (gradient.size() != w_current.size()) return false;

        const double sigma_m_sq = std::exp(w_current(0));
        const double denom = half_cauchy_A_sq + sigma_m_sq;
        if (denom > 0.0) {
            gradient(0) +=
                bayes_prior_weight * (sigma_m_sq / denom - 0.5);
        }

        for (Eigen::Index i = 1; i < w_current.size(); ++i) {
            const double ell_sq = std::exp(2.0 * w_current(i));
            const double denom_ls = student_t_nu * student_t_sigma_sq + ell_sq;
            if (denom_ls > 0.0) {
                gradient(i) +=
                    bayes_prior_weight *
                    ((2.0 * student_t_norm) * ell_sq / denom_ls - 1.0);
            }
        }

        if (use_magn_ceiling) {
            const double boundary_gap = max_log_magnSigma2 - w_current(0);
            double ignored_energy = 0.0;
            double* grad0 = &gradient(0);
            if (!detail::addLogBarrierPenalty(boundary_gap, -1.0,
                                              barrier_strength,
                                              ignored_energy, grad0)) {
                gradient.setZero();
                return false;
            }
        }

        if (settings.use_tail_lower_barrier && w_current.size() > 1) {
            for (Eigen::Index i = 1; i < w_current.size(); ++i) {
                const double gap =
                    w_current(i) - settings.tail_lower_barrier;
                double ignored_energy = 0.0;
                double* gradi = &gradient(i);
                if (!detail::addLogBarrierPenalty(gap, 1.0, barrier_strength,
                                                  ignored_energy, gradi)) {
                    gradient.setZero();
                    return false;
                }
            }
        }

        return gradient.allFinite();
    };

    auto evaluate_penalized = [&](const Eigen::VectorXd& w_current,
                                  double& energy,
                                  Eigen::VectorXd& gradient) {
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
        if constexpr (detail::HasMapEnergyOnly<ClassName>::value) {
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
    auto gradient_stationary = [](double energy,
                                  const Eigen::VectorXd& gradient) {
        return gradient.lpNorm<Eigen::Infinity>() <=
               std::sqrt(DBL_EPSILON) * (1.0 + std::fabs(energy));
    };

    double f = 0.0;
    Eigen::VectorXd grad(nparams);
    evaluate_penalized(w, f, grad);
    if (invalid_state(f, grad)) {
        this->failedOptim = true;
        return;
    }
    if (gradient_stationary(f, grad)) {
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
    std::deque<double> f_ref_hist;
    f_ref_hist.push_back(f);

    for (gpr::Index_t iter = 0; iter < settings.common.max_iter; ++iter) {
        if (settings.common.report_level >= 1) {
            log_man << " MAP-LBFGS iteration: " << iter << "\n";
        }

        Eigen::VectorXd direction;
        if (s_hist.empty()) {
            direction = -H0 * grad;
        } else {
            direction =
                gpr::optim::twoLoopRecursion(s_hist, y_hist, rho_hist, grad, H0);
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
                cacheInverseHessianApproximation(
                    s_hist, y_hist, rho_hist, H0, nparams);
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
                cacheInverseHessianApproximation(
                    s_hist, y_hist, rho_hist, H0, nparams);
            }
            return;
        }

        // GLL/Zhang-Hager nonmonotone Armijo (doi:10.1137/0723046,
        // doi:10.1137/S1052623403428208) uses the maximum finite objective
        // over the active L-BFGS window. A one-value window is ordinary Armijo.
        double line_search_reference = f;
        for (const double value : f_ref_hist) {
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
            if (holder.evaluateDirectionalCurvature(
                    x_ind, x, y, direction, directional_curvature) &&
                directional_curvature > 0.0 &&
                std::isfinite(directional_curvature)) {
                const double rayleigh_alpha = -slope / directional_curvature;
                if (rayleigh_alpha > 0.0 && std::isfinite(rayleigh_alpha)) {
                    alpha = std::min(alpha, rayleigh_alpha);
                }
            }
        }
        for (int ls = 0; ls < max_line_search; ++ls) {
            Eigen::VectorXd candidate = w + alpha * direction;
            double trial_f = 0.0;
            Eigen::VectorXd trial_grad(nparams);
            const double armijo_term = armijo * alpha * slope;
            if constexpr (detail::HasMapEnergyOnly<ClassName>::value) {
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
                            evaluate_penalized(candidate, trial_f,
                                               trial_grad);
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
                            evaluate_penalized(candidate, trial_f,
                                               trial_grad);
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
                cacheInverseHessianApproximation(
                    s_hist, y_hist, rho_hist, H0, nparams);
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
        const double func_tol =
            settings.common.tolerance_func * (1.0 + std::fabs(f_old));
        if (step.norm() <= step_tol || std::fabs(f_old - f) <= func_tol ||
            gradient_stationary(f, grad)) {
            this->failedOptim = false;
            cacheInverseHessianApproximation(s_hist, y_hist, rho_hist, H0,
                                             nparams);
            return;
        }
    }

    w = best_w;
    this->failedOptim = !accepted_any;
    if (!this->failedOptim) {
        cacheInverseHessianApproximation(s_hist, y_hist, rho_hist, H0,
                                         nparams);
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
