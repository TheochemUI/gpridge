// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file AcquisitionStrategy.h
 * @brief Acquisition strategies for GP-NEB OIE image selection.
 *
 * In one-image-evaluated (OIE) mode, only 1-3 images are evaluated with
 * the true potential per outer iteration. The acquisition strategy selects
 * which image to evaluate next based on GP predictions and uncertainties.
 *
 * From ChemGP neb_oie.rs.
 *
 * @see NEBPath
 */

#ifndef GPR_NEB_ACQUISITIONSTRATEGY_H_
#define GPR_NEB_ACQUISITIONSTRATEGY_H_

#include <Eigen/Dense>
#include <random>
#include <vector>

namespace gpr {
namespace neb {

/**
 * @brief Available acquisition strategies for image selection.
 */
enum class AcquisitionType {
    MaxVariance,          // Select image with highest GP variance
    MaxForce,             // Select image with highest NEB force
    UCB,                  // Upper confidence bound: |F| + kappa * sigma_perp
    ThompsonSampling,     // Sample from GP posterior, select max |F|
    IMSPE,                // Integrated mean squared prediction error
                          // reduction (Sacks 1989, R&W §5.4.2). Pick the
                          // chain image whose oracle observation maximally
                          // reduces summed chain posterior variance.
    ExpectedImprovement,  // EI for argmax-E saddle finding (R&W §5.4.1).
                          // Picks the chain image with the highest
                          // (mu - mu_best) Phi(z) + sigma phi(z).
    PriorityCascade,      // The legacy hand-ordered OIE selector (the
                          // current default behaviour of the OIE outer
                          // loop). Named explicitly so it remains
                          // selectable when other arms are added.
    TPE,                  // Tree-structured Parzen Estimator over the
                          // discrete interior-image index axis
                          // (docs/orgmode/design/oie_tpe_acquisition.org).
                          // Good/bad density ratio on a standardized
                          // information-gain utility; explore/exploit from
                          // the GP-UCB beta_t schedule (no kappa, no magic
                          // thresholds).
    PSBAX,                // Posterior-Sampling Bayesian Algorithm Execution
                          // (Cheng et al. NeurIPS 2024, arXiv:2410.20596;
                          // InfoBAX, Neiswanger et al. ICML 2021,
                          // arXiv:2104.09460). Samples the chain posterior
                          // covariance, runs the highest-interior-image saddle
                          // algorithm on each draw, and queries the image of
                          // maximal saddle-position disagreement (p_i*sigma_i).
                          // Non-degenerate even when MAP per-image variance is
                          // flat. Chain-level selector; logic in
                          // gpr/neb/oie/AcquisitionPolicy.cpp.
};

/**
 * @brief Predictive variance of one joint energy-and-gradient observation.
 *
 * Every oracle acquisition supplies both channels. Acquisition strategies may
 * project this joint record onto energy or perpendicular force according to
 * the quantity their objective resolves.
 */
struct ObservationVariance {
    double energy = 0.0;
    Eigen::VectorXd gradient;
};

/**
 * @brief Select the next image to evaluate via acquisition strategy.
 *
 * @param neb_forces NEB forces at each intermediate image
 * @param variances Joint energy-and-gradient variance at each intermediate
 *                  image
 * @param tangents Unit tangent vectors at each intermediate image
 * @param evaluated Which images have been evaluated this iteration
 * @param strategy Acquisition strategy to use
 * @param kappa UCB exploration parameter (for UCB strategy)
 * @param rng Random number generator (for Thompson sampling)
 * @return Index of the selected image (1-based, intermediate only)
 */
int selectNextImage(const std::vector<Eigen::VectorXd>& neb_forces,
                    const std::vector<ObservationVariance>& variances,
                    const std::vector<Eigen::VectorXd>& tangents,
                    const std::vector<bool>& evaluated,
                    AcquisitionType strategy, double kappa = 1.0,
                    std::mt19937* rng = nullptr);

/**
 * @brief Expand a single image index to a triplet {i-1, i, i+1}.
 *
 * Triplet evaluation ensures the improved tangent at the center image
 * uses ground-truth neighbors.
 *
 * @param center Center image index
 * @param n_total Total number of images (including endpoints)
 * @return Vector of image indices to evaluate
 */
std::vector<int> expandToTriplet(int center, int n_total);

/**
 * @brief Compute perpendicular GP variance (variance orthogonal to path
 * tangent).
 *
 * sigma_perp = sqrt(sum_d sigma_d^2 * (1 - tau_d^2))
 *
 * @param gradient_variance Per-component gradient variance
 * @param tangent Unit tangent vector
 * @return Perpendicular standard deviation
 */
double perpendicularSigma(const Eigen::VectorXd& gradient_variance,
                          const Eigen::VectorXd& tangent);

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_ACQUISITIONSTRATEGY_H_
