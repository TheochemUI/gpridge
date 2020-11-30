/*
 * SCG.cpp
 *
 *  Created on: 20 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "SCG.h"
#include "../../data_types/Coord.h"

namespace funcmin {

SCG::SCG() {
    
    check_derivative = false;
    report_level = 1;
    max_iter = 400;
    tolerance_func = 1e-4;
    tolerance_sol = 1e-4;
    lambda_limit = 1e20;
    lambda = 10.;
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

} /* namespace fmin */
