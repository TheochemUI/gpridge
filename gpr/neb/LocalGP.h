// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_NEB_LOCALGP_H_
#define GPR_NEB_LOCALGP_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <deque>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

#include "../linalg/ExactSum.h"
#include "../linalg/SafeMath.h"

namespace gpr {
namespace neb {

/// @brief Squared distance on the full input, including nonlocal atoms.
/// The live window, its history and the likelihood use the same reduction.
inline double localSquaredDistance(const Eigen::VectorXd& x,
                                   const Eigen::VectorXd& y)
{
    if (x.size() != y.size())
        throw std::invalid_argument("local GP input dimensions differ");
    linalg::ExactAccumulator<2> sum;
    for (Eigen::Index i = 0; i < x.size(); ++i)
        sum.addSquare(x(i) - y(i));
    return sum.value();
}

/// @brief Distance for the spacing seed and the duplicate threshold.
inline double localInputDistance(const Eigen::VectorXd& x,
                                 const Eigen::VectorXd& y)
{
    return std::sqrt(localSquaredDistance(x, y));
}

/**
 * @brief Squared-exponential Gaussian process with partial gradients.
 *
 * The input is the full Cartesian vector of a band image, so two images
 * that differ only in their substrate are distinct inputs and the data
 * stay consistent. Every observation supplies the energy and the
 * gradient on a fixed subset of coordinates, the atoms that carry the
 * band's motion, so an observation adds one row per local coordinate
 * plus one. The kernel is isotropic with one length scale, the mean is
 * the highest retained energy, and the noise is fixed per channel. The
 * factorisation grows by appended rows between window evictions.
 */
class LocalCartesianGP {
public:
    LocalCartesianGP(Eigen::Index input_dim,
                     std::vector<Eigen::Index> gradient_dofs);
    LocalCartesianGP(const LocalCartesianGP&) = default;
    LocalCartesianGP& operator=(const LocalCartesianGP&) = default;
    LocalCartesianGP(LocalCartesianGP&&) noexcept = default;
    LocalCartesianGP& operator=(LocalCartesianGP&&) noexcept = default;
    ~LocalCartesianGP() = default;

    Eigen::Index inputDim() const noexcept
    {
        return input_dim_;
    }
    Eigen::Index gradientDim() const noexcept
    {
        return dim_;
    }
    const std::vector<Eigen::Index>& gradientDofs() const noexcept
    {
        return dofs_;
    }
    int size() const noexcept
    {
        return static_cast<int>(obs_.size());
    }

    /// Standard deviation of the energy and gradient channels.
    void setNoise(double energy_sigma, double gradient_sigma);
    /// Retain at most this many observations; the oldest quarter leaves
    /// together once the window overflows.
    void setWindow(int max_observations);
    /// Admissible length scale range in input units.
    void setLengthScaleBounds(double lower, double upper);
    /// Seed hyperparameters before the first fit.
    void setHyperparameters(double signal_variance, double length_scale);
    /// Length scale from the median nearest-neighbour spacing of the
    /// retained inputs times `factor`, and the signal variance from the
    /// spread of the retained energies.
    void setHyperparametersFromData(double factor);

    /**
     * @brief Append an observation.
     *
     * `x` is the full input and `local_gradient` the gradient on the
     * gradient coordinates. An input within `duplicate_distance` of one
     * retained observation replaces that observation in place. Nonfinite
     * values, and a gradient coordinate outside `x`, are rejected and the
     * model is unchanged. A non-finite separation does not match a row.
     */
    /// Distance at which `add` replaces an observation when the caller
    /// does not pass a wider reach.
    static constexpr double default_duplicate_distance = 1e-7;

    bool add(const Eigen::VectorXd& x, double energy,
             const Eigen::VectorXd& local_gradient,
             double duplicate_distance = default_duplicate_distance);

    /**
     * @brief Separation at which two inputs are one observation.
     *
     * At least `duplicate_distance`. Wider when, at the length-scale
     * floor, the squared-exponential energy kernel has fallen from the
     * signal variance by the diagonal noise variance. A closer pair is
     * one observation at every admissible length scale.
     */
    double sameInputDistance(
        double duplicate_distance = default_duplicate_distance) const;

    /// @brief Inputs of the retained observations, oldest first.
    void retainedInputs(std::vector<Eigen::VectorXd>& inputs) const;

    /// Maximise the marginal likelihood over (signal variance, length
    /// scale) with at most `max_iterations` quasi-Newton iterations, then
    /// condition. A zero iteration budget preserves the supplied kernel.
    /// Returns the negative log marginal likelihood of the retained model.
    double fit(int max_iterations,
               const std::function<bool()>& stop_requested = {});

    /// Condition the posterior on the retained observations with the
    /// current hyperparameters, appending rows when the retained set only
    /// grew since the last conditioning.
    void condition();
    bool ready() const noexcept
    {
        return conditioned_;
    }

    /// @brief Posterior mean energy and gradient on the gradient coordinates.
    /// The gradient may reuse the query vector.
    void predict(const Eigen::VectorXd& x, double& energy,
                 Eigen::VectorXd& local_gradient) const;
    /// Posterior energy variance at x.
    double energyVariance(const Eigen::VectorXd& x) const;

    double signalVariance() const noexcept
    {
        return sf2_;
    }
    double lengthScale() const noexcept
    {
        return ell_;
    }
    double mean() const noexcept
    {
        return mean_;
    }
    /// Negative log marginal likelihood at the current hyperparameters.
    double negativeLogMarginalLikelihood() const;

    /// Negative log marginal likelihood and its gradient with respect to
    /// (log signal variance, log length scale).
    double objective(const Eigen::Vector2d& theta,
                     Eigen::Vector2d& gradient) const;

private:
    struct Observation {
        Eigen::VectorXd x;
        Eigen::VectorXd local;  // x restricted to the gradient coordinates
        double energy;
        Eigen::VectorXd gradient;
    };

    Eigen::Index block() const noexcept
    {
        return dim_ + 1;
    }
    Eigen::Index rows() const noexcept
    {
        return static_cast<Eigen::Index>(obs_.size()) * block();
    }
    bool localPosition(const Eigen::VectorXd& x, Eigen::VectorXd& local) const;
    struct Kernel;
    void assemble(double sf2, double ell, Eigen::MatrixXd& K,
                  Eigen::MatrixXd* dK_dlogell,
                  Eigen::MatrixXd* cross = nullptr) const;
    void crossBlock(const Eigen::VectorXd& x, Eigen::MatrixXd& Kx,
                    bool energy_only) const;
    void applyNoise(Eigen::MatrixXd& K) const;
    struct ObjectiveFactor;
    Eigen::Vector2d logParameters() const;
    double evaluateObjective(double sf2, double ell,
                             Eigen::Vector2d* gradient,
                             ObjectiveFactor* factor = nullptr) const;
    Eigen::VectorXd targets(double mean) const;
    void conditionTargets();
    double meanStatistic() const;
    void acceptFactor(ObjectiveFactor* fitted = nullptr);
    void fullCondition();
    bool appendCondition();

    Eigen::Index input_dim_;
    Eigen::Index dim_;
    std::vector<Eigen::Index> dofs_;
    std::deque<Observation> obs_;
    int window_ = 32;
    double sf2_ = 1.0;
    double ell_ = 1.0;
    double ell_lower_ = 0.05;
    double ell_upper_ = 50.0;
    double noise_energy_ = 1e-3;
    double noise_gradient_ = 1e-3;
    double mean_ = 0.0;
    bool conditioned_ = false;
    // Rows of the current factor and the observations they cover.
    Eigen::Index factored_obs_ = 0;
    bool structure_changed_ = true;
    // Copies share the factor for solves. Only a sole owner can border it.
    std::shared_ptr<safemath::SpdFactor> spd_factor_;
    Eigen::VectorXd alpha_;
};

/// One measured geometry in the local-band history.
struct LocalObservation {
    Eigen::VectorXd x;
    double energy = 0.0;
    Eigen::VectorXd gradient;
    int slot = 0;
};

/**
 * @brief Keep one history row per inseparable geometry.
 *
 * An input within `reach` overwrites that row in place and does not
 * drop another row. A new input is appended, and the oldest row leaves
 * only while the deque is past the window. `window` is floored at 2,
 * as `setWindow` does. Returns true when an existing row was
 * overwritten. Non-finite values, and a row whose width differs from
 * the retained history, are rejected and the deque is unchanged.
 */
inline bool retainLocalObservation(std::deque<LocalObservation>& rows,
                                   const LocalObservation& incoming, int window,
                                   double reach)
{
    if (!std::isfinite(incoming.energy) || !incoming.x.allFinite() ||
        !incoming.gradient.allFinite())
        return false;
    if (!rows.empty() &&
        (rows.front().x.size() != incoming.x.size() ||
         rows.front().gradient.size() != incoming.gradient.size()))
        return false;
    const int kept = std::max(2, window);
    const bool reach_ok = std::isfinite(reach);
    for (auto& row: rows) {
        if (!reach_ok || row.x.size() != incoming.x.size() ||
            row.gradient.size() != incoming.gradient.size())
            continue;
        const double dist = localInputDistance(row.x, incoming.x);
        if (std::isfinite(dist) && dist <= reach) {
            row = incoming;
            return true;
        }
    }
    rows.push_back(incoming);
    while (static_cast<int>(rows.size()) > kept && rows.size() > 1)
        rows.pop_front();
    return false;
}

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_LOCALGP_H_
