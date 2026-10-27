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
    MaxVariance,          // Select image with highest posterior force variance
    MaxForce,             // Select image with highest NEB force
    UCB,                  // Upper confidence bound: force magnitude + kappa * sigma_perp
    ThompsonSampling,     // Sample from GP posterior, select maximum force magnitude
    IMSPE,                // GP-OIE chain IMSPE (Sacks 1989, R&W 5.4.2).
                          // selectNextImage scores joint energy+gradient
                          // variance, not the chain IMSPE reduction.
    ExpectedImprovement,  // EI for argmax-E saddle finding (R&W 5.4.1).
                          // selectNextImage scores energy variance.
    PriorityCascade,      // GP-OIE outer-loop cascade selector.
                          // selectNextImage scores joint energy+gradient
                          // variance.
    TPE,                  // GP-OIE interior-index TPE
                          // (oie::selectTpeOracleTarget). selectNextImage
                          // scores joint energy+gradient variance and
                          // does not use kappa.
    PSBAX,                // GP-OIE chain PS-BAX (Cheng et al. NeurIPS
                          // 2024; InfoBAX, Neiswanger et al. ICML 2021).
                          // selectNextImage scores joint energy+gradient
                          // variance.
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
 * @brief Select the next unevaluated intermediate image by a per-image score.
 *
 * This helper scores each image independently. It does not run the
 * chain-level TPE, PS-BAX, or IMSPE selectors used by the GP-OIE
 * outer loop.
 *
 *   MaxVariance         force-variance trace
 *   MaxForce            ||F_NEB||
 *   UCB                 ||F_NEB|| + kappa * sigma_perp
 *   ThompsonSampling    N(||F_NEB||, sigma_perp) if rng is set
 *   ExpectedImprovement energy variance
 *   IMSPE, TPE, PSBAX,
 *   PriorityCascade     joint energy+gradient variance trace
 *
 * @param neb_forces NEB forces at each intermediate image
 * @param variances Joint energy-and-gradient variance at each intermediate
 *                  image
 * @param tangents Unit tangent vectors at each intermediate image
 * @param evaluated Which images have been evaluated this iteration
 * @param strategy Acquisition strategy to use
 * @param kappa UCB exploration weight. Used only for AcquisitionType::UCB.
 * @param rng Random number generator (for Thompson sampling)
 * @return Index into the intermediate-image arrays (0-based), or -1 if
 *         every image is already evaluated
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
