/*
 * GaussianProcessRegression.h
 *
 *  Created on: 3 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_ML_GAUSSIANPROCESSREGRESSION_H_
#define GPR_ML_GAUSSIANPROCESSREGRESSION_H_

#include <cmath>

namespace gpr {

class GaussianProcessRegression {
public:
    GaussianProcessRegression();
    virtual ~GaussianProcessRegression();

    void initialize();

    void update();

private:
    double sigma2;
    double jitter_sigma2;
    double tol_fun;
    double tol_X;
    uint8_t optimization_alg;
};

} /* namespace gpr */

#endif /* GPR_ML_GAUSSIANPROCESSREGRESSION_H_ */
