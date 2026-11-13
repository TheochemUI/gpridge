// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file LaplaceINLA.h
 * @brief INLA-style Laplace approximation of the GP/TP hyperparameter
 * posterior.
 *
 * Implements the outer-level Laplace approximation from Rue et al. (2009)
 * "Approximate Bayesian inference for latent Gaussian models by using
 * integrated nested Laplace approximations", Section 6.5 (the CCD grid).
 *
 * Compared to BayesianModelAveraging's uniform tensor-product grid, INLA
 * places 1 + 2p + 2^p points (9 for p=2 hyperparameters) in the standardised
 * hyperparameter space z = Lambda^{1/2} U^T (theta - theta*) where
 * H = U Lambda U^T is the observed-information Hessian at the MAP theta*.
 *
 * For GP and MVT-marginal TP the inner likelihood is closed form
 * (FactorizedLikelihood::evaluateGP / evaluateTP); the outer CCD grid is
 * the full story.
 *
 * Math pinned symbolically in
 * python/tests/test_sympy_laplace.py (V1-V5, plus the SexpatCF
 * inverse-distance-space instantiation).
 */

#ifndef GPR_ML_LAPLACEINLA_H_
#define GPR_ML_LAPLACEINLA_H_

#include <Eigen/Dense>
#include <functional>
#include <memory>
#include <vector>

#include "../../backend/Macros.h"

namespace gpr {
namespace linalg {
class BackendContext;
}

class ObservationLikelihood;

struct INLAPrediction {
    Eigen::VectorXd mean;      ///< INLA-averaged predictive mean
    Eigen::VectorXd variance;  ///< law-of-total-variance over the grid
    int n_grid_points;         ///< 1 + 2p + 2^p for a p-dim CCD
};

/**
 * @brief Laplace / INLA uncertainty quantifier over GP/TP hyperparameters.
 *
 * Usage:
 *   LaplaceINLA inla;
 *   inla.setTheta0(theta_star);          // MAP from SCG
 *   inla.setHessian(H);                  // p x p, from assembleExactHessian
 *   inla.buildGrid();                    // 1 + 2p + 2^p CCD points
 *   inla.fit(y, kernel_builder, log_prior);
 *   INLAPrediction p = inla.predict(y, kernel_builder);
 *
 * The KernelBuilder callback signature takes the RAW hyperparameter vector
 * theta directly (caller owns the log-base convention). This differs from
 * BayesianModelAveraging::KernelBuilder, which takes (lengthscale, noise)
 * in linear space; callers who want to share a kernel closure across
 * LaplaceINLA and BMA should write two adapters rather than rely on
 * implicit coercion inside either class.
 *
 * LOAD-BEARING CONTRACT: the LAST element of theta is always log-noise
 * (natural log). LaplaceINLA extracts it internally for
 * FactorizedLikelihood::evaluateGP / evaluateTP.
 */
class LaplaceINLA {
public:
    /// Closed-form NLML path used per-grid-point. Inner-Laplace (NON_GAUSSIAN)
    /// is opt-in scaffolding covered by a separate bead.
    enum class Likelihood {
        GAUSSIAN_CLOSED_FORM,  ///< FactorizedLikelihood::evaluateGP
        T_CLOSED_FORM,  ///< FactorizedLikelihood::evaluateTP (MVT marginal)
        NON_GAUSSIAN    ///< Inner Laplace via ObservationLikelihood (future)
    };

    /// Builds kernel matrices from the RAW hyperparameter vector theta.
    /// CONVENTION: the last element of theta is always log-noise (natural
    /// log). Callers own the log-base for the other components.
    /// Returns (K_XX, K_test_X, k_test_test_diag).
    using KernelBuilder =
        std::function<std::tuple<EigenMatrix, EigenMatrix, Eigen::VectorXd>(
            const Eigen::VectorXd& theta)>;

    /// Log prior over hyperparameters. Called at every grid point.
    /// Return 0.0 for a flat improper prior; any log density otherwise.
    using LogPrior = std::function<double(const Eigen::VectorXd& theta)>;

    /// MAP hyperparameters (log space if using the project's conventions).
    void setTheta0(const Eigen::VectorXd& theta_star);

    /// p x p observed-information Hessian at theta*. The spectrum must contain
    /// at least one positive finite curvature direction; mixed-curvature weak
    /// directions are converted to a proper posterior precision by
    /// setHessian().
    void setHessian(const Eigen::MatrixXd& H);

    /// Observed information in q free coordinates, with a full-column-rank
    /// p x q map from free increments to the ambient theta coordinates.
    void setHessian(const Eigen::MatrixXd& H,
                    const Eigen::MatrixXd& parameter_directions);

    void setLikelihood(Likelihood lik)
    {
        lik_ = lik;
    }
    Likelihood likelihood() const
    {
        return lik_;
    }

    /// TP hyperprior (only used when lik_ == T_CLOSED_FORM).
    void setTPHyperprior(double a, double b)
    {
        tp_a_ = a;
        tp_b_ = b;
    }

    /// Attach a non-Gaussian observation likelihood. Only consulted when
    /// lik_ == NON_GAUSSIAN; the branch throws if this was never attached
    /// (fail fast rather than silently falling back to Gaussian).
    void setObservationLikelihood(std::shared_ptr<ObservationLikelihood> ol)
    {
        ol_ = std::move(ol);
    }

    /**
     * @brief Build the CCD grid in theta-space from (theta*, H).
     *
     * Places 1 center, 2p axial, and 2^p factorial-corner points at
     * z = 0, +/- f0 * e_i, and (+/- f0/sqrt(p), ..., +/- f0/sqrt(p))
     * in standardised z-space, then maps back to theta-space via
     * theta_k = theta* + U Lambda^{-1/2} z_k.
     *
     * Grid-rule weights w_k^grid are chosen so the rule integrates z
     * (to zero) and z z^T (to identity) exactly against N(0, I). These
     * match Rue et al. 2009 eq. 6.5 and the moments validated by
     * test_ccd_grid_moments_p2 in python/tests/test_sympy_laplace.py.
     *
     * @param f0 Radius in standardised space. Pass a negative value
     *           (default) to use Rue's default sqrt(p + 2).
     * @param include_corners Include the 2^p factorial corner points
     *           (default true). When false, only the 1 + 2p axial
     *           subset is built; the corner Cholesky factorisations
     *           that dominate per-call BMA / LAPLACE-CCD wall are
     *           skipped. Both rules preserve the Gaussian first and
     *           second moments; the corner points change higher mixed
     *           moments. At p = 4 the axial rule uses K = 9 points
     *           instead of K = 25, with weights normalized for those
     *           nine points.
     */
    void buildGrid(double f0 = -1.0, bool include_corners = true);

    /**
     * @brief Evaluate the per-grid-point correction rho_k = exp(-Delta phi_k)
     *        and build the final normalised weights.
     *
     * Needs the kernel builder so it can evaluate the true log p(y|theta_k)
     * + log p(theta_k) at each grid point. The Rue correction ratio is
     *
     *   rho_k = [ p(y|theta_k) * p(theta_k) * pi_G(theta*) ]
     *         / [ p(y|theta*) * p(theta*) * pi_G(theta_k) ]
     *
     * where pi_G is the Laplace Gaussian surrogate N(theta*, H^-1). In the
     * linear-Gaussian limit phi is exactly quadratic and rho_k = 1
     * everywhere (see test_rho_k_is_one_on_quadratic_phi).
     *
     * @param y Training targets.
     * @param kernel_builder Same callback as BMA uses.
     * @param log_prior Log prior over hyperparameters (pass a zero-returning
     *                  lambda for a flat improper prior).
     */
    void fit(const Eigen::VectorXd& y, KernelBuilder kernel_builder,
             LogPrior log_prior);

    /**
     * @brief Predictive moments at the test points embedded in the kernel
     *        builder's K_test_X / k_test_test outputs.
     *
     * @returns INLAPrediction with law-of-total-variance applied to the
     *          CCD mixture over theta_k's posterior predictive.
     */
    INLAPrediction predict(const Eigen::VectorXd& y,
                           KernelBuilder kernel_builder) const;
    INLAPrediction predict(const Eigen::VectorXd& y, KernelBuilder kb,
                           linalg::BackendContext& workspace) const;

    /// Grid accessors (for testing).
    [[nodiscard]] const std::vector<Eigen::VectorXd>& gridPoints()
        const noexcept
    {
        return theta_k_;
    }
    [[nodiscard]] const Eigen::VectorXd& gridWeights() const noexcept
    {
        return w_grid_;
    }
    [[nodiscard]] const Eigen::VectorXd& finalWeights() const noexcept
    {
        return w_final_;
    }
    [[nodiscard]] int p() const noexcept
    {
        return static_cast<int>(theta_star_.size());
    }
    [[nodiscard]] int nGridPoints() const noexcept
    {
        return static_cast<int>(theta_k_.size());
    }
    /// Standardised CCD radius. Negative before buildGrid.
    [[nodiscard]] double gridRadius() const noexcept
    {
        return f0_;
    }
    /// MAP hyperparameter point set by setTheta0. Used by SVGD initFromCCD.
    [[nodiscard]] const Eigen::VectorXd& theta0() const noexcept
    {
        return theta_star_;
    }

    /// Posterior-covariance square root L_scale = U * Lambda^{-1/2} in
    /// z-space. The posterior covariance is H^{-1} = L_scale * L_scale^T.
    /// Used by the 2nd-order TCOV correction in
    /// GaussianProcessRegression::calculatePotentialLaplace.
    [[nodiscard]] const Eigen::MatrixXd& lScale() const noexcept
    {
        return L_scale_;
    }

    /// Ambient covariance of the posterior at theta*. Tied directions
    /// have zero variance normal to their parameter subspace.
    /// Assembled as L_scale * L_scale^T from the cached eigendecomposition;
    /// cheaper than calling inverse() and numerically stable because
    /// setHessian() stores a strictly positive spectrum.
    /// Returns an empty matrix if setHessian was never called.
    [[nodiscard]] Eigen::MatrixXd hessianInverse() const
    {
        if (L_scale_.size() == 0) return Eigen::MatrixXd{};
        return L_scale_ * L_scale_.transpose();
    }

    /// Effective observed-information precision used to map the CCD grid.
    /// This includes any precision-form regularization applied by setHessian().
    [[nodiscard]] Eigen::MatrixXd precisionMatrix() const
    {
        if (U_.size() == 0 || lambda_.size() == 0) return Eigen::MatrixXd{};
        return U_ * lambda_.asDiagonal() * U_.transpose();
    }

private:
    double evaluateNLMLAtTheta(const Eigen::VectorXd& y, KernelBuilder kb,
                               const Eigen::VectorXd& theta) const;

    Eigen::VectorXd theta_star_;
    Eigen::MatrixXd H_;
    Eigen::MatrixXd U_;        ///< dual directions of the precision factor
    Eigen::VectorXd lambda_;   ///< eigenvalues of H
    Eigen::MatrixXd L_scale_;  ///< U * Lambda^{-1/2} for z -> theta
    double f0_ = -1.0;

    std::vector<Eigen::VectorXd> theta_k_;
    std::vector<Eigen::VectorXd> z_k_;
    Eigen::VectorXd w_grid_;   ///< CCD quadrature weights (sum to 1)
    Eigen::VectorXd w_final_;  ///< w_grid * rho_k / Z  (posterior weights)

    Likelihood lik_ = Likelihood::GAUSSIAN_CLOSED_FORM;
    double tp_a_ = 1e-20;
    double tp_b_ = 1e-20;

    std::shared_ptr<ObservationLikelihood> ol_;

    bool fitted_ = false;
};

}  // namespace gpr

#endif  // GPR_ML_LAPLACEINLA_H_
