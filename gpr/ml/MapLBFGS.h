// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef GPR_ML_MAP_LBFGS_H_
#define GPR_ML_MAP_LBFGS_H_

#include <Eigen/Dense>
#include <deque>

#include "../../backend/Macros.h"
#include "../../structures/Structures.h"
#include "MapObjective.h"
#include "MapPriorBarrier.h"

namespace funcmin {

/**
 * @brief Limited-memory BFGS optimizer for the MAP hyperparameter objective.
 *
 * Uses the same weakly-informative MAP objective regularisation as SCG and the
 * shared gpr::optim L-BFGS kernel. The scalar initial inverse Hessian is the
 * Barzilai-Borwein BB2 scale (doi:10.1093/imanum/8.1.141). The line search is
 * GLL/Zhang-Hager nonmonotone Armijo (doi:10.1137/0723046;
 * doi:10.1137/S1052623403428208).
 */
class MapLBFGS {
public:
    MapLBFGS();
    bool failedOptim;
    virtual ~MapLBFGS();

    // lengthscale_rho0: per-pairtype descriptor spread (rho0_k), the
    // scale-free anchor for the default lengthscale prior in MapObjective.h.
    // Empty (the default) falls back to the raw-unit Student-t prior.
    template <typename ClassName, typename FuncName>
    void optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                  const Eigen::VectorXd& y, Eigen::VectorXd& w,
                  FuncName func_to_min, ClassName& holder, double,
                  const Eigen::VectorXd& lengthscale_rho0 = Eigen::VectorXd(),
                  const MapObjectiveConfig* objective_config = nullptr);

    inline void setAlgorithmSettings(
        const gpr::ScgOptimizationSettings& _settings);
    [[nodiscard]] inline bool hasInverseHessianApproximation() const noexcept;
    [[nodiscard]] inline const Eigen::MatrixXd& inverseHessianApproximation()
        const noexcept;
    [[nodiscard]] inline Eigen::VectorXd applyInverseHessianApproximation(
        const Eigen::VectorXd& gradient) const;

private:
    gpr::ScgOptimizationSettings settings;
    Eigen::MatrixXd inverse_hessian_approximation_;
    bool inverse_hessian_approximation_valid_ = false;
    inline void clearInverseHessianApproximation() noexcept;
    inline void cacheInverseHessianApproximation(
        const std::deque<Eigen::VectorXd>& s_hist,
        const std::deque<Eigen::VectorXd>& y_hist,
        const std::deque<double>& rho_hist, double H0, Eigen::Index nparams);
};

}  // namespace funcmin

#include "MapLBFGS.inl"

#endif  // GPR_ML_MAP_LBFGS_H_
