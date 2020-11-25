/*
 * SCG.h
 *
 *  Created on: 20 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_ML_SCG_H_
#define GPR_ML_SCG_H_

#include "../../backend/Macros.h"
#include "../../data_types/Coord.h"
#include "../../structures/Structures.h"
#include <Eigen/Dense>

/**
 * \namespace fmin
 * \brief Function minimization algorithms
 */
namespace funcmin {

/**
 * \brief Scaled cConjugate Gradient optimization.
 */
class SCG {
public:
    SCG();
    virtual ~SCG();
    
    /**
     * \brief Optimization function.
     * Incorporates Squared Conjugate Gradient method.
     * @param x Covariance matrix
     * @param y
     * @param w GP parameters
     * @param func_to_min Full name of the function that should be used during the minimization
     *                    process (e.g. Class::Function)
     * @param holder Object of the class that owns the function \e func_to_min
     */
    template <typename ClassName, typename FuncName>
    void optimize(const Eigen::MatrixXd& x,
                  const Eigen::VectorXd& y,
                  Eigen::VectorXd& w,
                  FuncName func_to_min,
                  ClassName& holder);
    
    inline void setCheckForDerivative(bool value) {
        
        check_derivative = value;
    }
    
    inline void setReportLevel(uint8_t value) {
        
        report_level = value;
    }
    
    inline void setMaxIterations(Index_t value) {
        
        max_iter = value;
    }
    
    inline void setToleranceForFunction(double value) {
        
        tolerance_func = value;
    }
    
    inline void setToleranceForSolution(double value) {
        
        tolerance_sol = value;
    }
    
    inline void setLambdaLimit(double value) {
        
        lambda_limit = value;
    }
    
private:
    double findMaxAbsValue(const Eigen::VectorXd& vec);
    
    bool isNanCoeff(const Eigen::VectorXd& vec);
    
    bool isInfCoeff(const Eigen::VectorXd& vec);
    
private:
    bool check_derivative;
    uint8_t report_level;
    Index_t max_iter;
    double tolerance_func;
    double tolerance_sol;
    double lambda_limit;
};

} /* namespace funcmin */

#include "SCG.inl"

#endif /* GPR_ML_SCG_H_ */
