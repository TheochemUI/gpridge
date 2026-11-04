// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef GPR_ML_MAP_LBFGS_INL_
#define GPR_ML_MAP_LBFGS_INL_

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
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
    // The test forms (trial - reference) - linear_term. Let s be the largest
    // of the three magnitudes and u = eps / 2. Each input, taken as correctly
    // rounded, is off by at most u s, and the two subtractions add at most
    // 2 u s and 3 u s (Higham 2002, section 2.2). The test cannot resolve a
    // margin below that 8 u s = 4 eps s.
    const double scale = std::max(
        std::abs(trial), std::max(std::abs(reference), std::abs(linear_term)));
    return 4.0 * std::numeric_limits<double>::epsilon() * scale;
}

inline bool satisfiesSufficientDecrease(double trial, double reference,
                                        double linear_term)
{
    if (!std::isfinite(trial) || !std::isfinite(reference) ||
        !std::isfinite(linear_term)) {
        return false;
    }
    return (trial - reference) - linear_term <=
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
    double f = 0.0;
    Eigen::VectorXd grad(nparams);
    evaluate_penalized(w, f, grad);
    if (invalid_state(f, grad)) {
        this->failedOptim = true;
        return;
    }
    // Euclidean ||g||_2 against min(tolerance_func, tolerance_sol), the
    // same stop as rgmin L-BFGS. On a bound, an outward component is not
    // a feasible direction and is set to zero. There is no absolute
    // infinity-norm floor: that floor would accept a point the caller
    // asked to drive tighter than sqrt(eps).
    const double gradient_tol =
        std::min(settings.common.tolerance_func, settings.common.tolerance_sol);
    const Eigen::VectorXd& lower = map_cfg.parameter_lower;
    const Eigen::VectorXd& upper = map_cfg.parameter_upper;
    auto project_to_box = [&](Eigen::VectorXd point) {
        if (lower.size() == point.size()) point = point.cwiseMax(lower);
        if (upper.size() == point.size()) point = point.cwiseMin(upper);
        return point;
    };
    auto free_gradient = [&](const Eigen::VectorXd& point, Eigen::VectorXd g) {
        if (lower.size() == point.size()) {
            for (Eigen::Index i = 0; i < point.size(); ++i) {
                if (point(i) <= lower(i) && g(i) > 0.0) g(i) = 0.0;
            }
        }
        if (upper.size() == point.size()) {
            for (Eigen::Index i = 0; i < point.size(); ++i) {
                if (point(i) >= upper(i) && g(i) < 0.0) g(i) = 0.0;
            }
        }
        return g;
    };
    auto active_bound_count = [&](const Eigen::VectorXd& point,
                                  const Eigen::VectorXd& g) {
        int count = 0;
        if (lower.size() == point.size()) {
            for (Eigen::Index i = 0; i < point.size(); ++i)
                if (point(i) <= lower(i) && g(i) > 0.0) ++count;
        }
        if (upper.size() == point.size()) {
            for (Eigen::Index i = 0; i < point.size(); ++i)
                if (point(i) >= upper(i) && g(i) < 0.0) ++count;
        }
        return count;
    };
    const auto gradient_met = [&](const Eigen::VectorXd& point,
                                  const Eigen::VectorXd& g) {
        const Eigen::VectorXd projected = free_gradient(point, g);
        return projected.allFinite() && projected.norm() <= gradient_tol;
    };
    auto log_exit = [&](const char* branch, long iterations) {
        if (settings.common.report_level < 1) return;
        const Eigen::VectorXd projected = free_gradient(w, grad);
        log_man << " MAP-LBFGS exit: " << branch << " iterations "
                << iterations << " projected gradient " << projected.norm()
                << " active bounds " << active_bound_count(w, grad) << "\n";
    };
    if (gradient_met(w, grad)) {
        log_exit("gradient-tolerance", 0);
        this->failedOptim = false;
        return;
    }

    std::deque<Eigen::VectorXd> s_hist;
    std::deque<Eigen::VectorXd> y_hist;
    std::deque<double> rho_hist;
    // The rgmin path runs with 10 correction pairs: RgminOpt leaves
    // rgmin_control_t::memory at 0, and rgmin selects 10 for that value.
    constexpr std::size_t max_pairs = 10;
    // The nonmonotone reference spans the last M = 10 accepted values, the
    // window of Birgin, Martinez and Raydan (doi:10.1137/S1052623497330963),
    // section 3.
    constexpr std::size_t reference_window = 10;
    // Once a pair is stored, H0 = s'y / y'y (Nocedal and Wright, equation
    // 7.20). Before that the first trial is normalized to unit length, so
    // this placeholder never reaches an iterate.
    double H0 = 1.0;
    bool have_scale = false;
    // Sufficient decrease, Nocedal and Wright, 2nd ed., section 3.1,
    // equation (3.7a), with the constant c1 = 1e-4 they recommend.
    constexpr double armijo = 1.0e-4;
    const double unit_roundoff = std::numeric_limits<double>::epsilon() / 2.0;
    // A zero max_iter sets no limit of its own. The loop then stops after
    // 200 iterations per parameter, the budget SciPy's BFGS takes when it is
    // given none.
    // SciPy 1.11.4, scipy/optimize/_optimize.py, _minimize_bfgs:
    // maxiter = len(x0) * 200 when maxiter is None.
    constexpr int kScipyIterationsPerParameter = 200;
    const gpr::Index_t iteration_budget =
        settings.common.max_iter > 0
            ? settings.common.max_iter
            : static_cast<gpr::Index_t>(kScipyIterationsPerParameter *
                                        nparams);

    // Every exit returns best_w, the latest accepted point whose value is
    // within tolerance_func of the lowest value seen. The nonmonotone
    // search can accept a value above an earlier one, so best_w can be an
    // earlier iterate than the one that met the stop. Values closer than
    // tolerance_func are not told apart, and the later point is kept.
    const double value_resolution =
        std::max(0.0, settings.common.tolerance_func);
    Eigen::VectorXd best_w = w;
    double best_f = f;
    std::deque<double> f_ref_hist;
    f_ref_hist.push_back(f);
    long iterations = 0;

    auto finish = [&](const char* branch, bool converged) {
        log_exit(branch, iterations);
        w = best_w;
        this->failedOptim = !converged;
        if (converged) {
            cacheInverseHessianApproximation(s_hist, y_hist, rho_hist, H0,
                                             nparams);
        }
    };

    for (gpr::Index_t iter = 0; iter < iteration_budget; ++iter) {
        ++iterations;
        const Eigen::VectorXd g_free = free_gradient(w, grad);
        if (settings.common.report_level >= 1) {
            log_man << " MAP-LBFGS iteration: " << iter
                    << " projected gradient " << g_free.norm()
                    << " active bounds " << active_bound_count(w, grad)
                    << "\n";
        }
        auto restrict_free = [&](Eigen::VectorXd vector) {
            for (Eigen::Index i = 0; i < vector.size(); ++i) {
                if (g_free(i) == 0.0 && grad(i) != 0.0) vector(i) = 0.0;
            }
            return vector;
        };
        std::deque<Eigen::VectorXd> s_free;
        std::deque<Eigen::VectorXd> y_free;
        std::deque<double> rho_free;
        for (std::size_t pair = 0; pair < s_hist.size(); ++pair) {
            const Eigen::VectorXd s_pair = restrict_free(s_hist[pair]);
            const Eigen::VectorXd y_pair = restrict_free(y_hist[pair]);
            const double sy = s_pair.dot(y_pair);
            if (!(sy > 0.0) || !std::isfinite(sy)) continue;
            s_free.push_back(s_pair);
            y_free.push_back(y_pair);
            rho_free.push_back(1.0 / sy);
        }
        Eigen::VectorXd direction;
        if (s_free.empty()) {
            direction = -H0 * g_free;
        } else {
            direction = gpr::optim::twoLoopRecursion(s_free, y_free, rho_free,
                                                     g_free, H0);
        }
        direction = restrict_free(direction);
        if (direction.size() != nparams || !direction.allFinite() ||
            !(g_free.dot(direction) < 0.0)) {
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            direction = restrict_free(-H0 * g_free);
        }
        const double direction_norm = direction.norm();
        if (!(direction_norm > 0.0) || !std::isfinite(direction_norm)) {
            const bool met = gradient_met(w, grad);
            finish(met ? "gradient-tolerance" : "no-direction", met);
            return;
        }
        const double slope = g_free.dot(direction);
        if (!(slope < 0.0) || !std::isfinite(slope)) {
            const bool met = gradient_met(w, grad);
            finish(met ? "gradient-tolerance" : "bad-slope", met);
            return;
        }

        // With a stored pair, H0 is the spectral scale and the unit step is
        // the quasi-Newton convention. Without one, -H0 g carries no scale,
        // and the first trial moves unit length instead. That is the first
        // step min(1/||d||, 1e10) that lnsrlb of L-BFGS-B 3.0 takes without
        // bounds (doi:10.1145/2049662.2049669). A unit change of a
        // log-parameter multiplies its hyperparameter by e. Either trial
        // point is unchanged when the objective is scaled by a positive
        // constant. The box shortens the step where the ray meets a bound, as
        // stpmx does in lnsrlb.
        double alpha = have_scale ? 1.0 : 1.0 / direction_norm;
        double box_alpha = std::numeric_limits<double>::infinity();
        for (Eigen::Index i = 0; i < nparams; ++i) {
            if (lower.size() == nparams && direction(i) < 0.0 &&
                std::isfinite(lower(i)) && w(i) > lower(i)) {
                box_alpha =
                    std::min(box_alpha, (lower(i) - w(i)) / direction(i));
            }
            if (upper.size() == nparams && direction(i) > 0.0 &&
                std::isfinite(upper(i)) && w(i) < upper(i)) {
                box_alpha =
                    std::min(box_alpha, (upper(i) - w(i)) / direction(i));
            }
        }
        if (box_alpha < alpha) alpha = box_alpha;
        const double unit_alpha = alpha;
        if (!(alpha > 0.0) || !std::isfinite(alpha)) {
            const bool met = gradient_met(w, grad);
            finish(met ? "gradient-tolerance" : "zero-alpha", met);
            return;
        }
        if constexpr (detail::HasDirectionalCurvature<ClassName>::value) {
            double directional_curvature = 0.0;
            if (holder.evaluateDirectionalCurvature(x_ind, x, y, direction,
                                                    directional_curvature) &&
                directional_curvature > 0.0 &&
                std::isfinite(directional_curvature)) {
                const double rayleigh_alpha = -slope / directional_curvature;
                if (rayleigh_alpha > 0.0 && std::isfinite(rayleigh_alpha) &&
                    rayleigh_alpha < unit_alpha) {
                    alpha = rayleigh_alpha;
                }
            }
        }

        // Nonmonotone Armijo (Grippo, Lampariello and Lucidi 1986,
        // doi:10.1137/0723046). The reference is the largest finite value in
        // the window. A one-value window is ordinary Armijo against the
        // current value.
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
        bool first_trial = true;
        double last_trial_f = std::numeric_limits<double>::quiet_NaN();
        double last_predicted = 0.0;
        double first_alpha = alpha;
        double first_trial_f = std::numeric_limits<double>::quiet_NaN();
        // The curvature estimate may place the first trial short of the step
        // above. If that shorter trial never decreases the objective, the
        // search repeats from the step above, already shortened to the box.
        bool repeat_from_unit = alpha < unit_alpha;
        do {
        first_trial = true;
        while (true) {
            Eigen::VectorXd candidate = project_to_box(w + alpha * direction);
            for (Eigen::Index i = 0; i < nparams; ++i) {
                if (lower.size() == nparams && direction(i) < 0.0 &&
                    std::isfinite(lower(i)) &&
                    !(alpha * direction(i) > lower(i) - w(i))) {
                    candidate(i) = lower(i);
                }
                if (upper.size() == nparams && direction(i) > 0.0 &&
                    std::isfinite(upper(i)) &&
                    !(alpha * direction(i) < upper(i) - w(i))) {
                    candidate(i) = upper(i);
                }
            }
            const Eigen::VectorXd step_now = candidate - w;
            if (!(step_now.norm() > 0.0)) break;
            const double predicted = g_free.dot(step_now);
            last_predicted = predicted;
            if (!(predicted < 0.0)) break;
            double trial_f = 0.0;
            Eigen::VectorXd trial_grad(nparams);
            const double armijo_term = armijo * predicted;
            bool have_trial = false;
            if constexpr (detail::HasMapObjectiveValue<ClassName>::value) {
                if constexpr (detail::HasGradientAfterEnergy<ClassName>::value) {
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
                        have_trial = !invalid_state(trial_f, trial_grad) &&
                                     detail::satisfiesSufficientDecrease(
                                         trial_f, line_search_reference,
                                         armijo_term);
                    }
                } else if (first_trial) {
                    evaluate_penalized(candidate, trial_f, trial_grad);
                    have_trial = !invalid_state(trial_f, trial_grad) &&
                                 detail::satisfiesSufficientDecrease(
                                     trial_f, line_search_reference,
                                     armijo_term);
                } else {
                    evaluate_penalized_energy(candidate, trial_f);
                    if (detail::satisfiesSufficientDecrease(
                            trial_f, line_search_reference, armijo_term)) {
                        evaluate_penalized(candidate, trial_f, trial_grad);
                        have_trial = !invalid_state(trial_f, trial_grad) &&
                                     detail::satisfiesSufficientDecrease(
                                         trial_f, line_search_reference,
                                         armijo_term);
                    }
                }
            } else {
                evaluate_penalized(candidate, trial_f, trial_grad);
                have_trial = !invalid_state(trial_f, trial_grad) &&
                             detail::satisfiesSufficientDecrease(
                                 trial_f, line_search_reference, armijo_term);
            }
            last_trial_f = trial_f;
            if (first_trial) first_trial_f = trial_f;
            first_trial = false;
            if (have_trial) {
                accepted_w = std::move(candidate);
                accepted_grad = std::move(trial_grad);
                accepted_f = trial_f;
                accepted = true;
                break;
            }
            // A rejected step is halved. Any fixed factor in (0, 1) is
            // scale-free, and one half is the factor of Armijo's rule
            // (doi:10.2140/pjm.1966.16.1). The search ends when the step is
            // at most u (1 + ||w||): u ||w|| bounds the normwise rounding of
            // the stored iterate, and the 1 keeps u as the floor near w = 0.
            alpha *= 0.5;
            if (!(alpha * direction_norm > unit_roundoff * (1.0 + w.norm())))
                break;
        }
        if (accepted || !repeat_from_unit) break;
        repeat_from_unit = false;
        alpha = unit_alpha;
        } while (true);

        if (!accepted) {
            // A scaled quasi-Newton step that cannot decrease the objective
            // is dropped. The search restarts once from the normalized
            // steepest descent step before it reports failure.
            if (!s_hist.empty() || have_scale) {
                s_hist.clear();
                y_hist.clear();
                rho_hist.clear();
                H0 = 1.0;
                have_scale = false;
                continue;
            }
            if (settings.common.report_level >= 1) {
                // %.16e writes at most 24 characters and %.8e at
                // most 16. The fixed text is 82 characters and the
                // line ends in one newline, so the payload is at
                // most 203 and the buffer adds the terminating NUL.
                constexpr int kRejectionReportChars = 204;
                char buffer[kRejectionReportChars];
                std::snprintf(
                    buffer, sizeof(buffer),
                    " MAP-LBFGS rejected trial value %.16e from %.16e first "
                    "alpha %.8e first value %.16e predicted %.8e alpha %.8e\n",
                    last_trial_f, f, first_alpha, first_trial_f, -last_predicted,
                    alpha);
                log_man << buffer;
            }
            const bool met = gradient_met(w, grad);
            finish(met ? "gradient-tolerance" : "linesearch-fail", met);
            return;
        }

        const Eigen::VectorXd full_step = accepted_w - w;
        Eigen::VectorXd step = full_step;
        Eigen::VectorXd y_update = accepted_grad - grad;
        const Eigen::VectorXd g_new = free_gradient(accepted_w, accepted_grad);
        for (Eigen::Index i = 0; i < nparams; ++i) {
            const bool fixed_old = g_free(i) == 0.0 && grad(i) != 0.0;
            const bool fixed_new = g_new(i) == 0.0 && accepted_grad(i) != 0.0;
            if (fixed_old || fixed_new) {
                step(i) = 0.0;
                y_update(i) = 0.0;
            }
        }
        // L-BFGS-B stores a pair only when s'y > eps (-g's), the curvature
        // against the first-order decrease (mainlb in version 3.0). Both
        // sides scale with the objective, and neither depends on the
        // parameter scale. A pair that fails is skipped, and the stored
        // pairs stay.
        const double sy = step.dot(y_update);
        const double first_order_decrease = -g_free.dot(step);
        if (std::isfinite(sy) && sy > 0.0 &&
            sy > std::numeric_limits<double>::epsilon() * first_order_decrease) {
            H0 = gpr::optim::barzilaiBorweinInverseScale(step, y_update, H0);
            have_scale = true;
            s_hist.push_back(step);
            y_hist.push_back(y_update);
            rho_hist.push_back(1.0 / sy);
            while (s_hist.size() > max_pairs) {
                s_hist.pop_front();
                y_hist.pop_front();
                rho_hist.pop_front();
            }
        }

        w = accepted_w;
        grad = accepted_grad;
        f = accepted_f;
        f_ref_hist.push_back(f);
        while (f_ref_hist.size() > reference_window) {
            f_ref_hist.pop_front();
        }
        if (!(f > best_f + value_resolution)) {
            best_f = std::min(best_f, f);
            best_w = w;
        }

        const double step_tol =
            settings.common.tolerance_sol * (1.0 + w.norm());
        const bool step_stop =
            settings.stationarity_step_stop && full_step.norm() <= step_tol;
        if (gradient_met(w, grad) || step_stop) {
            finish(gradient_met(w, grad) ? "gradient-tolerance" : "step-stop",
                   true);
            return;
        }
    }

    // The iteration budget is exhausted. The point is not accepted as
    // converged, and the inverse-Hessian cache is not updated.
    finish("budget", false);
}

inline void MapLBFGS::setAlgorithmSettings(
    const gpr::ScgOptimizationSettings& _settings)
{
    settings = _settings;
}

}  // namespace funcmin

#endif  // GPR_ML_MAP_LBFGS_INL_
