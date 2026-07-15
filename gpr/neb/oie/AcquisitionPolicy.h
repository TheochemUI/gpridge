// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file AcquisitionPolicy.h
 * @brief TPE-style OIE acquisition over the discrete interior-image axis.
 *
 * Ports the validated prototype refs/tpe_oie_prototype.py to C++, per the
 * design doc docs/orgmode/design/oie_tpe_acquisition.org. The policy scores
 * every interior NEB image for either force accuracy or saddle-identity
 * resolution and selects the oracle target by the Tree-structured Parzen
 * Estimator good/bad density ratio (Bergstra 2011, Optuna's TPESampler).
 *
 * Every threshold is data-derived or a standard schedule:
 *   - the good/bad split uses Optuna's gamma quantile min(ceil(0.1 M), 25);
 *   - the Parzen bandwidth uses Optuna's adjacency gaps + magic-clip;
 *   - the explore/exploit weight is the GP-UCB beta_t schedule of Srinivas
 *     et al. 2010 (no kappa);
 *   - the confidence gate and the saddle-exists predicate are functions of
 *     the live posterior and the band energy span.
 *
 * No env vars, no problem-specific tunables. The only literals are the
 * reference algorithm's own quantile/clip constants (0.1, 25, 100).
 */

#ifndef GPR_NEB_OIE_ACQUISITIONPOLICY_H_
#define GPR_NEB_OIE_ACQUISITIONPOLICY_H_

#include <Eigen/Dense>
#include <cstdint>
#include <vector>

namespace gpr {
namespace neb {
namespace oie {

enum class TpeObjective {
    ForceAccuracy = 0,
    SaddleIdentity,
};

[[nodiscard]] const char* tpeObjectiveName(TpeObjective objective) noexcept;

[[nodiscard]] const char* tpeObjectiveLogName(
    bool evaluated, TpeObjective objective) noexcept;

[[nodiscard]] TpeObjective tpeObjectiveForSaddleState(
    bool ci_active, bool candidate_confident,
    bool chain_certificate_met) noexcept;

/**
 * @brief Result of a TPE acquisition pick over the interior band.
 */
struct TpePickResult {
    // Full-band image index (1 .. n_images-2) selected for the oracle, or -1
    // when there is no eligible interior image.
    int image_index = -1;
    // True in force-accuracy mode when the confidence gate passed AND an
    // interior energy maximum sits strictly above both endpoints, so the pick
    // is the true interior maximum rather than a TPE density pick.
    bool from_ci_saddle = false;
    // True when the band is globally confident at this outer iteration.
    bool confident = false;
    // True when an interior maximum strictly exceeds both endpoint energies.
    bool saddle_exists = false;
    // The standardized per-interior-image utility (size n_images-2), exposed
    // for tracing / tests.
    std::vector<double> interior_utility;
};

/**
 * @brief OIE acquisition over the currently informative band images.
 *
 * The objective separates residual-force refinement from resolving which
 * image is the posterior saddle. The eligibility mask uses whole-band
 * indexing. Empty means every interior image is eligible; otherwise only
 * nonzero interior entries participate in saddle exploitation or the TPE
 * good/bad density model.
 */
class AcquisitionPolicy {
public:
    explicit AcquisitionPolicy(
        std::vector<char> eligible_images = {},
        TpeObjective objective = TpeObjective::ForceAccuracy);

    [[nodiscard]] TpePickResult selectTpeOracleTarget(
        const std::vector<double>& energies,
        const std::vector<double>& posterior_energy_variance,
        const std::vector<double>& force_norm,
        const std::vector<double>& force_variance, int outer_iter) const;

private:
    [[nodiscard]] bool eligible(int image_index, int n_images) const;

    std::vector<char> eligible_images_;
    TpeObjective objective_ = TpeObjective::ForceAccuracy;
};

/**
 * @brief Result of a PS-BAX acquisition pick over the interior band.
 */
struct PsBaxPickResult {
    // Interior image index (0 .. m-1) selected for the oracle, or -1 when
    // there is no eligible interior image. Map to a full-band index by +1.
    int image_index = -1;
    // The modal saddle location (argmax saddle_prob); the consensus saddle.
    int modal_index = -1;
    // Empirical saddle-location distribution p_i over interior images (size m):
    // fraction of posterior samples whose highest-energy interior image is i.
    std::vector<double> saddle_prob;
    // Per-interior-image PS-BAX disagreement score p_i * sigma_i (size m).
    std::vector<double> score;
};

/**
 * @brief GP-UCB exploration schedule sqrt(beta_t), Srinivas et al. 2010.
 *
 * beta_t = 2 log(|D| t^2 pi^2 / (6 delta)), delta = 1/t, for a finite decision
 * set of size |D| at outer iteration t. Returns sqrt(beta_t). Self-scaling:
 * grows with iteration and band size, no hand-set kappa.
 */
double ucbBeta(int outer_iter, int n_candidates);

/**
 * @brief Probability that a Gaussian challenger equals or exceeds a Gaussian
 * reference under the independent-marginal difference approximation.
 */
double gaussianExceedanceProbability(double reference_mean,
                                     double reference_variance,
                                     double challenger_mean,
                                     double challenger_variance);

/**
 * @brief Strict interior maximum above BOTH endpoints (no single-hump
 * assumption: any interior image above max(E0, E_last) qualifies).
 *
 * @param energies Whole-band energies, indexed [0 .. n_images-1].
 */
bool saddleExists(const std::vector<double>& energies);

/**
 * @brief Global-confidence gate without a magic threshold.
 *
 * The band is confident when the worst-case UCB half-width on the energies,
 * beta_t * max interior std, has shrunk below the saddle PROMINENCE
 * (interior max above the higher endpoint): posterior uncertainty no longer
 * reaches across the barrier being resolved. The prominence, not the whole
 * span, is the yardstick -- the span includes the reaction energy, which on
 * an exothermic band dwarfs the barrier and fires confidence before the
 * saddle is resolved. beta_t is the GP-UCB schedule; the prominence is
 * data. Confidence implies saddleExists (prominence > 0).
 *
 * @param energies Whole-band energies [0 .. n_images-1].
 * @param posterior_energy_variance Whole-band posterior energy variance.
 * @param outer_iter Outer iteration t (1-based for the schedule).
 */
bool confidenceMet(const std::vector<double>& energies,
                   const std::vector<double>& posterior_energy_variance,
                   int outer_iter);

/**
 * @brief Per-interior-image standardized OIE utility (the TPE objective).
 *
 * Standardizes each channel (energy, |F|, VarE, VarF) across the interior
 * images, then combines exploit (energy toward the saddle + residual NEB
 * force accuracy via force posterior variance — not mean |F|) and explore
 * (energy variance as PE coupling) weighted by the
 * GP-UCB beta_t schedule. When the band is not yet globally confident the
 * energy-exploit term is dropped so variance reduction dominates
 * (explore-then-exploit ordering).
 *
 * All inputs are whole-band [0 .. n_images-1]; the returned vector has size
 * n_images-2 (interior only).
 */
std::vector<double> oieUtility(
    const std::vector<double>& energies,
    const std::vector<double>& posterior_energy_variance,
    const std::vector<double>& force_norm,
    const std::vector<double>& force_variance, int outer_iter, bool confident);

/**
 * @brief Per-image value of information for resolving the interior argmax.
 *
 * The current posterior-mean maximum and every challenger share the Gaussian
 * probability that the challenger can change the maximum. Multiplying that
 * probability by the queried image's posterior standard deviation directs
 * measurements to the side of each unresolved comparison that can still
 * reduce saddle-identity risk.
 */
std::vector<double> saddleIdentityUtility(
    const std::vector<double>& energies,
    const std::vector<double>& posterior_energy_variance);

/**
 * @brief TPE acquisition over the DISCRETE interior-image index axis.
 *
 * Splits interior indices into "good" (top gamma by utility) and "bad", fits
 * Parzen l(x) on good and g(x) on bad, and returns argmax_x [log l(x) -
 * log g(x)] over the exhaustive interior candidate set (Optuna's _compare
 * specialized to the finite discrete space). Returns the interior index in
 * [0 .. M-1]; map to a full-band index by adding 1.
 */
int tpePick(const std::vector<double>& interior_utility);

/**
 * @brief Full OIE target decision with the strict-saddle CI constraint and
 * every interior image eligible.
 *
 * Implements the control flow of the design doc: confident + saddle_exists ->
 * the true interior energy maximum (CI candidate); otherwise the TPE density
 * pick (explore-only utility when not confident, full utility when confident
 * but no saddle).
 *
 * Inputs are whole-band [0 .. n_images-1]; force_variance may be empty (the
 * explore arm then uses energy variance only).
 */
TpePickResult selectTpeOracleTarget(
    const std::vector<double>& energies,
    const std::vector<double>& posterior_energy_variance,
    const std::vector<double>& force_norm,
    const std::vector<double>& force_variance, int outer_iter);

/**
 * @brief PS-BAX acquisition over the DISCRETE interior-image axis.
 *
 * Cheng et al. NeurIPS 2024 (arXiv:2410.20596); InfoBAX, Neiswanger et al.
 * ICML 2021 (arXiv:2104.09460). Draws num_samples band-energy vectors
 * e ~ N(interior_energy_mean, K_post) from the chain posterior covariance
 * (eigen square root, robust to the PSD-but-singular flat-variance case), runs
 * the saddle algorithm (argmax interior image) on each, and scores image i by
 * p_i * sigma_i where p_i is the empirical saddle-location probability and
 * sigma_i = sqrt(K_post(i,i)). Returns argmax_i score_i. Deterministic in seed.
 */
PsBaxPickResult selectPsBaxOracleTarget(
    const std::vector<double>& interior_energy_mean,
    const Eigen::MatrixXd& K_post, int num_samples = 256,
    std::uint64_t seed = 0);

}  // namespace oie
}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_OIE_ACQUISITIONPOLICY_H_
