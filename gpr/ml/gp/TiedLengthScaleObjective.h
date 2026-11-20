// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#ifndef GPR_ML_GP_TIEDLENGTHSCALEOBJECTIVE_H_
#define GPR_ML_GP_TIEDLENGTHSCALEOBJECTIVE_H_

#include <Eigen/Core>

#include "../GaussianProcessRegression.h"

namespace gpr {
namespace detail {

/// Tied length scales: a tie group is one parameter, its leader. The
/// wrapped objective is evaluated at the tied point (members copied from
/// their leader) and the
/// leader's gradient entry is the group sum, the derivative of the
/// objective restricted to the tied subspace; the members' entries are
/// zero. The optimizer therefore solves the base-type problem in the fine
/// parameter storage (scripts/derive_tied_length_scales.py).
template <class Inner>
struct TiedLengthScaleObjective {
    Inner& inner;
    GaussianProcessRegression& gp;

private:
    struct GradientScope {
        GaussianProcessRegression& gp;
        bool previous;
        explicit GradientScope(GaussianProcessRegression& model)
            : gp(model), previous(model.tied_length_scale_gradient_)
        {
            gp.tied_length_scale_gradient_ = true;
        }
        ~GradientScope()
        {
            gp.tied_length_scale_gradient_ = previous;
        }
        GradientScope(const GradientScope&) = delete;
        GradientScope& operator=(const GradientScope&) = delete;
    };

public:
    [[nodiscard]] Eigen::VectorXd tied(const Eigen::VectorXd& w) const
    {
        Eigen::VectorXd point = w;
        gp.tieLengthScaleParameters(point);
        return point;
    }

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const EigenMatrix& x,
                                   const Eigen::VectorXd& x_ind,
                                   const Eigen::VectorXd& y,
                                   EnergyAndGradient& energy_and_gradient)
    {
        const GradientScope scope(gp);
        inner.evaluateEnergyAndGradient(tied(w), x, x_ind, y,
                                        energy_and_gradient);
        gp.reduceTiedLengthScaleGradient(energy_and_gradient.gradient);
    }

    double evaluateEnergy(const Eigen::VectorXd& w, const EigenMatrix& x,
                          const Eigen::VectorXd& x_ind,
                          const Eigen::VectorXd& y)
    {
        if constexpr (requires(Inner& o) {
                          o.evaluateEnergy(w, x, x_ind, y);
                      }) {
            return inner.evaluateEnergy(tied(w), x, x_ind, y);
        } else {
            double energy = 0.0;
            Eigen::VectorXd gradient;
            EnergyAndGradient energy_and_gradient(energy, gradient);
            const GradientScope scope(gp);
            inner.evaluateEnergyAndGradient(tied(w), x, x_ind, y,
                                            energy_and_gradient);
            return energy;
        }
    }

    bool evaluateGradientAfterEnergy(const Eigen::VectorXd& w,
                                     const EigenMatrix& x,
                                     const Eigen::VectorXd& x_ind,
                                     const Eigen::VectorXd& y,
                                     Eigen::VectorXd& gradient)
    {
        if constexpr (requires(Inner& o) {
                          o.evaluateGradientAfterEnergy(w, x, x_ind, y,
                                                        gradient);
                      }) {
            const GradientScope scope(gp);
            const bool ok = inner.evaluateGradientAfterEnergy(tied(w), x, x_ind,
                                                              y, gradient);
            if (ok) gp.reduceTiedLengthScaleGradient(gradient);
            return ok;
        } else {
            return false;
        }
    }

    bool evaluateDirectionalCurvature(const Eigen::VectorXd& x_ind,
                                      const EigenMatrix& x,
                                      const Eigen::VectorXd& y,
                                      const Eigen::VectorXd& direction,
                                      double& curvature)
    {
        if constexpr (requires(Inner& o) {
                          o.evaluateDirectionalCurvature(x_ind, x, y, direction,
                                                         curvature);
                      }) {
            // A step of the leader moves every member with it.
            return inner.evaluateDirectionalCurvature(
                x_ind, x, y, tied(direction), curvature);
        } else {
            return false;
        }
    }

    [[nodiscard]] bool exactNlmlHessianVectorAvailable() const
    {
        if constexpr (requires(const Inner& o) {
                          o.exactNlmlHessianVectorAvailable();
                      }) {
            return inner.exactNlmlHessianVectorAvailable();
        } else {
            return false;
        }
    }

    bool evaluateNlmlHessianVector(const Eigen::VectorXd& x_ind,
                                   const EigenMatrix& x,
                                   const Eigen::VectorXd& y,
                                   const Eigen::VectorXd& direction,
                                   Eigen::VectorXd& product)
    {
        if constexpr (requires(Inner& o) {
                          o.evaluateNlmlHessianVector(x_ind, x, y, direction,
                                                      product);
                      }) {
            // A leader step moves every member. The reduced product is
            // J^T (H J v), which is what the tied gradient's derivative is.
            const bool ok = inner.evaluateNlmlHessianVector(
                x_ind, x, y, tied(direction), product);
            if (!ok) return false;
            gp.reduceTiedLengthScaleGradient(product);
            return product.size() == direction.size() && product.allFinite();
        } else {
            return false;
        }
    }

    bool assembleExactHessian(const Eigen::VectorXd& x_ind,
                              const EigenMatrix& x, const Eigen::VectorXd& y,
                              int parameters, Eigen::MatrixXd& hessian)
    {
        if constexpr (requires(Inner& o, Eigen::MatrixXd& candidate) {
                          o.assembleExactHessian(x_ind, x, y, parameters,
                                                 candidate);
                      }) {
            Eigen::MatrixXd fine;
            if (!inner.assembleExactHessian(x_ind, x, y, parameters, fine) ||
                fine.rows() != parameters || fine.cols() != parameters)
                return false;

            // theta_fine = J theta_tied. Every member row selects its
            // leader column, while unrelated parameters retain identity.
            Eigen::MatrixXd jacobian =
                Eigen::MatrixXd::Identity(parameters, parameters);
            const auto& ties = gp.lengthScaleTies();
            if (gp.lengthScaleTiesActive(ties.count())) {
                for (Index_t t = 0; t < ties.count(); ++t) {
                    const Eigen::Index row = 1 + t;
                    const Eigen::Index leader = ties.leader[t];
                    const Eigen::Index column = 1 + leader;
                    if (row >= parameters || leader < 0 || column >= parameters)
                        return false;
                    jacobian.row(row).setZero();
                    jacobian(row, column) = 1.0;
                }
            }
            hessian = jacobian.transpose() * fine * jacobian;
            return hessian.allFinite();
        } else {
            return false;
        }
    }
};

}  // namespace detail
}  // namespace gpr

#endif  // GPR_ML_GP_TIEDLENGTHSCALEOBJECTIVE_H_
