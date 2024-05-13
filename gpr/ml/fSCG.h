#ifndef FSCG_H_
#define FSCG_H_

#include "GaussianProcessRegression.h"
#include "SCG.h"

namespace funcmin {
struct fSCG : public SCG {
    fSCG();
    virtual ~fSCG();
    gpr::GaussianProcessRegression gpr_model;
    inline void optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                  const Eigen::VectorXd& y, Eigen::VectorXd& w, gpr::GaussianProcessRegression& gpr_model)
    {
        SCG::optimize(
            x, x_ind, y, w,
            &gpr::GaussianProcessRegression::evaluateEnergyAndGradient,
            gpr_model);
    }
};
}  // namespace funcmin

#endif  // FSCG_H_
