// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file HessianSurrogate.h
 * @brief Molecular Gaussian process trained on energies, gradients and
 * Hessians.
 *
 * GaussianProcessRegression learns energies and gradients. Its posterior
 * Hessian transverse to a sampled path is then an extrapolation. This
 * model also observes Hessians, for surfaces where one Hessian is
 * affordable at a few geometries and a rate needs the curvature between
 * them.
 *
 * The energy is a function of the inverse interatomic distances, so
 * translations and rotations are exact. With f_p = 1/r_p and one length
 * l_g per unordered pair of atom types,
 *   k(x, x') = s^2 exp(-1/2 sum_p ((f_p - f'_p) / l_g(p))^2).
 * Every observation is a linear functional of the energy in f: a gradient
 * row is t.grad_f with t = J u, a Hessian row adds the curvature of the
 * descriptor, u^T H v = t_u.(Hess_f) t_v + (d^2 f / du dv).grad_f. The
 * directions u are an orthonormal basis of the internal motions at each
 * geometry, so no reference geometry is chosen and planar or linear
 * geometries need no special case.
 */

#ifndef GPR_ML_HESSIAN_SURROGATE_H_
#define GPR_ML_HESSIAN_SURROGATE_H_

#include <Eigen/Dense>
#include <vector>

#include "backend/Macros.h"

namespace gpr {

/// @brief Standard deviations of the errors of one observed geometry, in
/// the units of the data. Zero means exact. The errors are independent, also
/// those of the two elements of the Hessian that mirror each other.
struct HessianSurrogateNoise {
    double energy = 0.0;
    double gradient = 0.0;
    double hessian = 0.0;
};

/// @brief Posterior mean of HessianSurrogate at one geometry.
struct HessianSurrogatePrediction {
    double energy = 0.0;
    /// Standard deviation of the energy at the fitted length scales, so too
    /// small when few exact observations determined them. Filled on request.
    double energy_deviation = 0.0;
    /// 3 n_atoms values. Filled on request.
    Eigen::VectorXd gradient;
    /// 3 n_atoms x 3 n_atoms, symmetric. Filled on request.
    Eigen::MatrixXd hessian;
};

/// @brief Gaussian process on inverse distances with energy, gradient and
/// Hessian rows.
class HessianSurrogate {
public:
    /**
     * @brief Set up a model without observations.
     * @param atom_types One label per atom. Pairs with the same two labels
     *        share a length scale.
     * @throws std::invalid_argument for fewer than two atoms.
     */
    explicit HessianSurrogate(const std::vector<int>& atom_types);

    /**
     * @brief Add one geometry.
     * @param positions 3 n_atoms Cartesian coordinates.
     * @param energy Energy.
     * @param gradient 3 n_atoms energy derivatives (not forces).
     * @param hessian 3 n_atoms x 3 n_atoms second derivatives, or nullptr.
     *        The symmetric part is used.
     * @param noise Errors of these values.
     * @throws std::invalid_argument for a wrong size, a value that is not
     *         finite, coincident atoms or a negative noise. The model is
     *         then unchanged.
     */
    void observe(const Eigen::VectorXd& positions, double energy,
                 const Eigen::VectorXd& gradient,
                 const Eigen::MatrixXd* hessian = nullptr,
                 const HessianSurrogateNoise& noise = {});

    /**
     * @brief Condition on the observations.
     * @param optimize Maximize the marginal likelihood over the length
     *        scales first, by L-BFGS from their current values. The signal
     *        variance is the maximizer for the length scales when every
     *        observation is exact, and is optimized with them otherwise.
     * @return False when the covariance does not factor; the previous fit
     *         is then kept.
     * @throws std::logic_error without observations.
     */
    [[nodiscard]] bool fit(bool optimize);

    /**
     * @brief Posterior mean, with the derivatives and the energy deviation
     * on request.
     * @throws std::logic_error before a successful fit.
     * @throws std::invalid_argument for a wrong size, a value that is not
     *         finite or coincident atoms.
     */
    [[nodiscard]] HessianSurrogatePrediction predict(
        const Eigen::VectorXd& positions, bool with_gradient, bool with_hessian,
        bool with_deviation) const;

    /**
     * @brief Negative log marginal likelihood at the given parameters.
     * @param log_parameters Logarithms of the length scales, then of the
     *        signal variance when an observation carries noise.
     * @param gradient Optional derivatives in the same order.
     * @return Plus infinity when the covariance does not factor.
     */
    double negativeLogLikelihood(const Eigen::VectorXd& log_parameters,
                                 Eigen::VectorXd* gradient) const;

    [[nodiscard]] int atomCount() const
    {
        return n_atoms_;
    }
    [[nodiscard]] int observationCount() const
    {
        return static_cast<int>(observations_.size());
    }
    [[nodiscard]] bool fitted() const
    {
        return fitted_;
    }
    /// One value per pair of atom types that occurs, ordered by (smaller
    /// label, larger label). Units of inverse length.
    [[nodiscard]] const Eigen::VectorXd& lengthScales() const
    {
        return length_scales_;
    }
    [[nodiscard]] double signalVariance() const
    {
        return signal_variance_;
    }
    [[nodiscard]] double logMarginalLikelihood() const
    {
        return log_likelihood_;
    }

private:
    struct Geometry {
        Eigen::VectorXd features;
        /// Bond vectors, one column per pair.
        Eigen::Matrix3Xd bonds;
    };
    struct Observation {
        Eigen::VectorXd features;
        /// Row functionals in f. Column 0..d-1: J u for the internal
        /// directions. Then, with a Hessian, d^2 f / du dv for u <= v.
        Eigen::MatrixXd rows;
        int directions = 0;
        bool has_hessian = false;
        /// Energy, gradient rows, Hessian rows.
        Eigen::VectorXd targets;
        Eigen::VectorXd noise_variances;

        [[nodiscard]] Eigen::Index count() const
        {
            return targets.size();
        }
    };
    struct Factor {
        EigenMatrix lower;
        /// Row scales that give the prior a unit diagonal.
        Eigen::VectorXd scale;
        /// (K / s^2)^-1 (y - mean).
        Eigen::VectorXd weights;
        double signal_variance = 1.0;
        double negative_log_likelihood = 0.0;
        /// Fraction of each row's prior variance on the diagonal.
        double shift = 0.0;
    };

    [[nodiscard]] Geometry geometry(const Eigen::VectorXd& positions) const;
    [[nodiscard]] Eigen::VectorXd metric(const Eigen::VectorXd& lengths) const;
    [[nodiscard]] double meanEnergy() const;
    /// signal_variance <= 0 selects its maximizer, for exact observations.
    [[nodiscard]] bool factorize(const Eigen::VectorXd& lengths,
                                 double signal_variance, Factor& out) const;

    int n_atoms_ = 0;
    int n_groups_ = 0;
    std::vector<int> first_;
    std::vector<int> second_;
    std::vector<int> group_;
    std::vector<Observation> observations_;
    Eigen::Index row_count_ = 0;
    bool noisy_ = false;

    Eigen::VectorXd length_scales_;
    double signal_variance_ = 1.0;
    double log_likelihood_ = 0.0;
    bool fitted_ = false;
    double mean_ = 0.0;
    Factor factor_;
    /// Observations the current fit was conditioned on.
    std::size_t fitted_observations_ = 0;
    /// Posterior mean as sum_j k_j (a_j + b_j.d + d.C_j d - tr C_j) in the
    /// scaled features, d = (f - f_j) / l.
    Eigen::VectorXd mean_values_;
    Eigen::MatrixXd mean_slopes_;
    std::vector<Eigen::MatrixXd> mean_curvatures_;
};

}  // namespace gpr

#endif  // GPR_ML_HESSIAN_SURROGATE_H_
