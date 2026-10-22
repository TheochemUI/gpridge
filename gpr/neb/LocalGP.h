// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef GPR_NEB_LOCALGP_H_
#define GPR_NEB_LOCALGP_H_

#include <Eigen/Dense>
#include <deque>
#include <vector>

namespace gpr {
namespace neb {

/**
 * @brief Squared-exponential Gaussian process over a Cartesian subset.
 *
 * The inputs are the coordinates of the atoms that carry a band's motion;
 * every observation supplies the energy and the gradient on those
 * coordinates. The kernel is isotropic with one length scale, the mean is
 * a constant taken from the energies, and the noise is fixed per channel.
 * A bounded window of the most recent observations is retained so that
 * the covariance matrix stays small enough to refit every outer iteration.
 */
class LocalCartesianGP {
public:
    explicit LocalCartesianGP(Eigen::Index dim);

    Eigen::Index dim() const noexcept { return dim_; }
    int size() const noexcept { return static_cast<int>(obs_.size()); }

    /// Standard deviation of the energy and gradient channels.
    void setNoise(double energy_sigma, double gradient_sigma);
    /// Retain at most this many observations; older ones leave first.
    void setWindow(int max_observations);
    /// Admissible length scale range in input units.
    void setLengthScaleBounds(double lower, double upper);
    /// Seed hyperparameters before the first fit.
    void setHyperparameters(double signal_variance, double length_scale);

    /**
     * @brief Append an observation.
     *
     * An input within `duplicate_distance` of a retained observation
     * replaces that observation instead of adding a near-duplicate row.
     * Nonfinite values are rejected and the model is unchanged.
     */
    bool add(const Eigen::VectorXd& x, double energy,
             const Eigen::VectorXd& gradient, double duplicate_distance = 1e-6);

    /// Maximise the marginal likelihood over (signal variance, length
    /// scale) with at most `max_iterations` quasi-Newton iterations, then
    /// condition. Returns the negative log marginal likelihood.
    double fit(int max_iterations);

    /// Condition the posterior on the retained observations with the
    /// current hyperparameters.
    void condition();
    bool ready() const noexcept { return conditioned_; }

    /// Posterior mean energy and gradient at x.
    void predict(const Eigen::VectorXd& x, double& energy,
                 Eigen::VectorXd& gradient) const;
    /// Posterior energy variance at x.
    double energyVariance(const Eigen::VectorXd& x) const;

    double signalVariance() const noexcept { return sf2_; }
    double lengthScale() const noexcept { return ell_; }
    double mean() const noexcept { return mean_; }
    /// Negative log marginal likelihood at the current hyperparameters.
    double negativeLogMarginalLikelihood() const;

    /// Negative log marginal likelihood and its gradient with respect to
    /// (log signal variance, log length scale).
    double objective(const Eigen::Vector2d& theta,
                     Eigen::Vector2d& gradient) const;

private:
    struct Observation {
        Eigen::VectorXd x;
        double energy;
        Eigen::VectorXd gradient;
    };

    Eigen::Index rows() const noexcept
    {
        return static_cast<Eigen::Index>(obs_.size()) * (dim_ + 1);
    }
    void assemble(double sf2, double ell, Eigen::MatrixXd& K,
                  Eigen::MatrixXd* dK_dlogell) const;
    void crossBlock(const Eigen::VectorXd& x, Eigen::MatrixXd& Kx) const;
    Eigen::VectorXd targets() const;
    double meanStatistic() const;

    Eigen::Index dim_;
    std::deque<Observation> obs_;
    int window_ = 48;
    double sf2_ = 1.0;
    double ell_ = 1.0;
    double ell_lower_ = 0.05;
    double ell_upper_ = 50.0;
    double noise_energy_ = 1e-4;
    double noise_gradient_ = 1e-3;
    double mean_ = 0.0;
    bool conditioned_ = false;
    Eigen::LLT<Eigen::MatrixXd> llt_;
    Eigen::VectorXd alpha_;
};

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_LOCALGP_H_
