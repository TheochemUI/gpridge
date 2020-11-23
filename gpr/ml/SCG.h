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

    void optimize(Eigen::VectorXd& x, void *(func_to_min)(const Eigen::VectorXd&,
                                                          const Eigen::MatrixXd&,
                                                          const Eigen::VectorXd&));

    void setCheckForDerivative(bool value) {
        check_derivative = value;
    }

    void setReportLevel(uint8_t value) {
        report_level = value;
    }

    void setMaxIterations(Index_t value) {
        max_iter = value;
    }

    void setToleranceForFunction(double value) {
        tolerance_func = value;
    }

    void setToleranceForSolution(double value) {
        tolerance_sol = value;
    }

    void setLambdaLimit(double value) {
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

} /* namespace fmin */

#endif /* GPR_ML_SCG_H_ */
