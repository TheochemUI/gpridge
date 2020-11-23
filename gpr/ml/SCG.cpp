/*
 * SCG.cpp
 *
 *  Created on: 20 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "SCG.h"
#include "../../data_types/Coord.h"
#include <cmath>
#include <algorithm>
#include <cfloat>

namespace funcmin {

SCG::SCG() {
    
    check_derivative = false;
    report_level = 1;
    max_iter = 400;
    tolerance_func = 1e-6;
    tolerance_sol = 1e-6;
    lambda_limit = 1e20;
}

SCG::~SCG() { }

double SCG::findMaxAbsValue(const Eigen::VectorXd& vec) {
    
    double res = 0.;
    
    for(Index_t n = 0; n < vec.rows(); ++n) {
        double abs_val = fabs(vec(n));
        if (abs_val > res) {
            res = abs_val;
        }
    }
    
    return res;
}


bool SCG::isNanCoeff(const Eigen::VectorXd& vec) {
    
    for(Index_t n = 0; n < vec.rows(); ++n) {
        if (std::isnan(vec(n)))
            return true;
    }
    
    return false;
}

bool SCG::isInfCoeff(const Eigen::VectorXd& vec) {
    
    for(Index_t n = 0; n < vec.rows(); ++n) {
        if (std::isinf(vec(n)))
            return true;
    }
    
    return false;
}

void SCG::optimize(const Eigen::MatrixXd& x,
                   const Eigen::VectorXd& y,
                   Eigen::VectorXd& w,
                   void *(func_to_min)(const Eigen::VectorXd&,
                                       EnergyAndGradient)
                   ) {
    
    double sigma0 = 1e-3;
    Index_t func_count=1;
    Index_t grad_count=1;
    double lambdamin = 1.0e-15;
    double lambdamax = 1.0e100;
    Index_t iter_counter = 0;
    bool success = true;
    Index_t nsuccess = 0;
    Index_t nparams = (Index_t)w.rows();
    
    Eigen::VectorXd gradnew, gradold;
    Eigen::VectorXd d;
    Eigen::VectorXd x_new, x_plus;
    
    double delta = 0., gamma = 0., kappa = 0., lambda = 0., Delta = 0.;
    double alpha = 0., mu = 0., beta = 0., sigma = 0.;
    
    double f_new = 0., f_old = 0., f_now = 0., f_val = 0.;       // FIXME: check data type
    double tmp = 0.;
    Eigen::VectorXd grad, grad_new, g_new, grad_old;
    Eigen::VectorXd g_plus;
    
    uint8_t exit_code = 0;
    
    // Initial function value and gradient
    // [fold,gradold] = fun(x);
    func_to_min(w, {&f_old, &grad_old});
    
    // Main optimization loop
    while(iter_counter < max_iter) {
        
        if (success) {
            mu = d.dot(grad_new);
            if (mu >= 0) {
                d = -grad_new;
                mu = d.dot(grad_new);
            }
            
            kappa = d.dot(d);
            
            if (kappa < DBL_EPSILON) {
                if (report_level >= 2) {
                    std::cout << "Gradient smaller than machine precission"
                    << "\n";
                }
                exit_code = 1;
                break;
            }
            
            sigma = sigma0 / sqrt(kappa);
            x_plus = w + sigma * d;
            // [tmp,gplus] = fun(xplus);
            func_to_min(x_plus, {&tmp, &g_plus});
            while (
                   (isInfCoeff(g_plus) || isNanCoeff(g_plus))
                   && !std::isnan(f_old)
                   ) {
                sigma = 2 * sigma;
                kappa = 0.25 * kappa;
                x_plus = w + sigma * d;
                // [tmp,gplus] = fun(xplus);
                func_to_min(x_plus, {&tmp, &g_plus});
            }
            ++func_count;
            ++grad_count;
            gamma = (d.dot(g_plus - grad_new)) / sigma;
        }
        
        // Increase effective curvature and evaluate step size alpha
        delta = gamma + lambda * kappa;
        if (delta <= 0.) {
            delta = lambda * kappa;
            lambda -= gamma / kappa;
        }
        
        alpha = -mu / delta;
        
        // Calculate the comparison ratio
        x_new = w + alpha * d;
        // [fnew,gnew] = fun(xnew);
        func_to_min(x_new, {&f_new, &g_new});
        ++func_count;
        ++grad_count;
        
        while (std::isinf(f_new) || std::isnan(f_new)) {
            std::cout
            << "Warning! Function value at xnew not finite or a number"
            << "\n";
            
            lambda = std::min(4. * lambda, lambdamax);
            delta = gamma + lambda*kappa;
            if (delta <= 0) {
                delta = lambda * kappa;
                lambda = lambda - gamma / kappa;
            }
            alpha = -mu / delta;
            x_new = w + alpha * d;
            // [fnew,gnew] = fun(xnew);
            func_to_min(x_new, {&f_new, &g_new});
            ++func_count;
            ++grad_count;
        }
        
        // check data types of f_new and f_old
        Delta = 2 * (f_new - f_old) / (alpha * mu);
        
        if (Delta >= 0) {
            success = 1;
            nsuccess = nsuccess + 1;
            w = x_new;
            f_now = f_new;
        }
        else {
            success = 0;
            f_now = f_old;
        }
        
        if (success) {
            if (findMaxAbsValue(d * alpha) < tolerance_sol) {
                f_val = f_new;
                exit_code = 2;
                break;
            } else if (std::fabs(f_new - f_old) < tolerance_func) {
                f_val=f_new;
                exit_code = 3;
                break;
            } else {
                // Update variables for new position
                f_old = f_new;
                f_val = f_new;
                grad_old = grad_new;
                grad_new = g_new;
                
                // If the gradient is zero then we are done.
                if (grad_new.dot(grad_new) < DBL_EPSILON) {    //  && all(isreal(grad_new)
                    grad = grad_new;
                    exit_code = 1;
                    break;
                }
            }
        }
        
        // Adjust lambda according to comparison ratio.
        if (Delta < 0.25) {
            lambda = std::min(4.0 * lambda, lambdamax);
        }
        if (Delta > 0.75) {
            lambda = std::max(0.5 * lambda, lambdamin);
        }
        
        // If scale parameter is at its limit, stop optimization
        if (lambda >= lambda_limit) {
            exit_code = 0;
            if (report_level >= 1) {
                std::cout << "Warning: Optimization stopped because lambda "
                "parameter reached limit. Check that the analytic "
                "gradients are correct!" << "\n";
            }
            grad=grad_new;
            f_val=f_new;
            break;
        }
        
        // Update search direction using Polak-Ribiere formula, or re-start
        // in direction of negative gradient after nparams steps.
        if (nsuccess == nparams) {
            d = -gradnew;
            nsuccess = 0;
        } else {
            if (success) {
                beta = (grad_old - grad_new).dot(gradnew) / mu;
                d = beta * d - grad_new;
            }
        }
        
        ++iter_counter;
    }
    
    // If we get here, then we haven't terminated in the given number of
    // iterations.
    exit_code = 0;
    if (report_level >= 1) {
        std::cout << "Maximum number of iterations has been exceeded." << "\n";
    }
    grad = grad_new;
    f_val = f_new;
    if (report_level >= 2) {
        std::cout << "Func-count " << func_count << ". Final f(x)=" << f_val
        << "." << "\n";
    }
}

} /* namespace fmin */
