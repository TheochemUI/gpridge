//
//  SCG.inl
//  gpr_dimer
//
//  Created by Maxim Masterov on 24/11/2020.
//

#ifndef SCG_h
#define SCG_h

#include <algorithm>
#include <cfloat>
#include <cmath>

#include "../../structures/Structures.h"
#include "../../managers/io//LogManager.h"

namespace funcmin {

template <typename ClassName, typename FuncName>
void SCG::optimize(const Eigen::MatrixXd& x, const Eigen::VectorXd& x_ind,
                   const Eigen::VectorXd& y, Eigen::VectorXd& w,
                   FuncName func_to_min, ClassName& holder)
{
    double sigma0 = 1e-4;
    Index_t func_count = 1;
    Index_t grad_count = 1;
    double lambdamin = 1.0e-15;
    double lambdamax = 1.0e100;
    Index_t iter_counter = 0;
    bool success = true;
    Index_t nsuccess = 0;
    Index_t nparams = (Index_t)w.rows();
    EnergyAndGradient energy_and_gradient;
    io::LogManager log_man;
    
    Eigen::VectorXd grad, grad_new, g_new, grad_old;
    Eigen::VectorXd g_plus;
    Eigen::VectorXd d;
    Eigen::VectorXd x_new, x_plus;

    double delta = 0., gamma = 0., kappa = 0., Delta = 0.;
    double alpha = 0., mu = 0., beta = 0., sigma = 0.;

    double f_new = 0., f_old = 0., f_now = 0.,
           f_val = 0.;  // FIXME: check data type
    double tmp = 0.;

    uint8_t exit_code = 0;

    // Initial function value and gradient
    energy_and_gradient.energy = &f_old;
    energy_and_gradient.gradient = &grad_old;
    (holder.*func_to_min)(w, x, x_ind, y, energy_and_gradient);
    
    grad_new = grad_old;
    d = -grad_new;
    
    if (settings.report_level >= 1)
        log_man << "\n";
        
    // Main optimization loop
    while (iter_counter < settings.max_iter) {
        if (settings.report_level >= 1)
            log_man << " Iteration: " << iter_counter << "\n";

        if (success) {
            mu = d.dot(grad_new);
            if (mu >= 0) {
                d = -grad_new;
                mu = d.dot(grad_new);
            }

            kappa = d.dot(d);

            if (kappa < DBL_EPSILON) {
                if (settings.report_level >= 2) {
                    log_man << " Gradient smaller than machine precission"
                              << "\n";
                }
                exit_code = 1;
                break;
            }

            sigma = sigma0 / sqrt(kappa);
            x_plus = w + sigma * d;
            energy_and_gradient.energy = &tmp;
            energy_and_gradient.gradient = &g_plus;
            (holder.*func_to_min)(x_plus, x, x_ind, y, energy_and_gradient);
            while ((isInfCoeff(g_plus) || isNanCoeff(g_plus)) &&
                   !std::isnan(f_old)) {
                sigma = 2. * sigma;
                kappa = 0.25 * kappa;
                x_plus = w + sigma * d;
                // [tmp,gplus] = fun(xplus);
                energy_and_gradient.energy = &tmp;
                energy_and_gradient.gradient = &g_plus;
                (holder.*func_to_min)(x_plus, x, x_ind, y, energy_and_gradient);
            }
            ++func_count;
            ++grad_count;
            gamma = (d.dot(g_plus - grad_new)) / sigma;
        }

        // Increase effective curvature and evaluate step size alpha
        delta = gamma + settings.lambda * kappa;

        if (delta <= 0.) {
            delta = settings.lambda * kappa;
            settings.lambda -= gamma / kappa;
        }

        alpha = -mu / delta;

        // Calculate the comparison ratio
        x_new = w + alpha * d;
        energy_and_gradient.energy = &f_new;
        energy_and_gradient.gradient = &g_new;
        (holder.*func_to_min)(x_new, x, x_ind, y, energy_and_gradient);
        ++func_count;
        ++grad_count;

        while (std::isinf(f_new) || std::isnan(f_new)) {
            log_man << " Warning! Function value at xnew not finite "
                         "or a number"
                      << "\n";

            settings.lambda = std::min(4. * settings.lambda, lambdamax);
            delta = gamma + settings.lambda * kappa;
            if (delta <= 0) {
                delta = settings.lambda * kappa;
                settings.lambda = settings.lambda - gamma / kappa;
            }
            alpha = -mu / delta;
            x_new = w + alpha * d;
            energy_and_gradient.energy = &f_new;
            energy_and_gradient.gradient = &g_new;
            (holder.*func_to_min)(x_new, x, x_ind, y, energy_and_gradient);
            ++func_count;
            ++grad_count;
        }

        // check data types of f_new and f_old
        Delta = 2 * (f_new - f_old) / (alpha * mu);

        if (Delta >= 0) {
            success = 1;
            ++nsuccess;
            w = x_new;
            f_now = f_new;
        } else {
            success = 0;
            f_now = f_old;
        }

        if (success) {
            if (findMaxAbsValue(d * alpha) < settings.tolerance_sol) {
                f_val = f_new;
                exit_code = 2;
                break;
            } else if (std::fabs(f_new - f_old) < settings.tolerance_func) {
                f_val = f_new;
                exit_code = 3;
                break;
            } else {
                // Update variables for new position
                f_old = f_new;
                f_val = f_new;
                grad_old = grad_new;
                grad_new = g_new;

                // If the gradient is zero then we are done.
                if (grad_new.dot(grad_new) <
                    DBL_EPSILON) {  //  && all(isreal(grad_new)
                    grad = grad_new;
                    exit_code = 1;
                    break;
                }
            }
        }

        // Adjust lambda according to comparison ratio.
        if (Delta < 0.25) {
            settings.lambda = std::min(4.0 * settings.lambda, lambdamax);
        }
        if (Delta > 0.75) {
            settings.lambda = std::max(0.5 * settings.lambda, lambdamin);
        }

        // If scale parameter is at its limit, stop optimization
        if (settings.lambda >= settings.lambda_limit) {
            exit_code = 0;
            if (settings.report_level >= 1) {
                log_man << " Warning: Optimization stopped because lambda "
                             "parameter reached limit. Check that the analytic "
                             "gradients are correct!"
                          << "\n";
            }
            grad = grad_new;
            f_val = f_new;
            break;
        }

        // Update search direction using Polak-Ribiere formula, or re-start
        // in direction of negative gradient after nparams steps.
        if (nsuccess == nparams) {
            d = -grad_new;
            nsuccess = 0;
        } else {
            if (success) {
                beta = (grad_old - grad_new).dot(grad_new) / mu;
                d = beta * d - grad_new;
            }
        }

        ++iter_counter;
    }

    // If we get here, then we haven't terminated in the given number of
    // iterations.
    exit_code = 0;
    if (settings.report_level >= 1 && iter_counter == settings.max_iter) {
        log_man << " Maximum number of iterations has been exceeded."
                  << "\n";
    }
    grad = grad_new;
    f_val = f_new;
    if (settings.report_level >= 2) {
        log_man << " Func-count " << func_count << ". Final f(x)=" << f_val
                  << "."
                  << "\n";
    }
    
    if (settings.report_level >= 1)
        log_man << "\n";
}

inline double SCG::findMaxAbsValue(const Eigen::VectorXd& vec)
{
    double res = 0.;

    for (Index_t n = 0; n < vec.rows(); ++n) {
        double abs_val = fabs(vec(n));
        if (abs_val > res) {
            res = abs_val;
        }
    }

    return res;
}

inline bool SCG::isNanCoeff(const Eigen::VectorXd& vec)
{
    for (Index_t n = 0; n < vec.rows(); ++n) {
        if (std::isnan(vec(n))) return true;
    }

    return false;
}

inline bool SCG::isInfCoeff(const Eigen::VectorXd& vec)
{
    for (Index_t n = 0; n < vec.rows(); ++n) {
        if (std::isinf(vec(n))) return true;
    }

    return false;
}

inline void SCG::setAlgorithmSettings(
    const OptimizationAlgorithmSettings& _settings)
{
    settings = _settings;
}
}  // namespace funcmin
#endif /* SCG_h */
