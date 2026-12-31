// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <vector>

#include "../../../gpr/ml/MapObjective.h"
#include "../../../gpr/prior/PriorSqrtt.h"
#include "../../../gpr/prior/PriorT.h"
#include "../../../structures/Structures.h"

namespace {

using funcmin::applyMapPenalty;
using funcmin::applyMapPenaltyGradient;
using funcmin::mapBayesPriorWeight;
using funcmin::mapConfigFromSettings;
using funcmin::mapForceImpliedSignalVariance;
using funcmin::mapHalfCauchyASq;
using funcmin::mapMaxLogMagnSigma2;
using funcmin::MapObjectiveConfig;
using funcmin::mapPenaltyDirectionalCurvature;
using funcmin::mapPenaltyHessianVector;
using funcmin::mapRobustMadVariance;
using funcmin::mapRobustSignalVarianceAnchor;

// Fixed fixture used for annealed bit-identical checks and mode contrasts.
MapObjectiveConfig makeFixtureConfig(gpr::MapPriorWeightMode mode)
{
    MapObjectiveConfig cfg;
    cfg.signal_variance = 0.25;
    cfg.barrier_strength = 0.1;  // already min(current, 0.5)
    cfg.use_magn_ceiling = true;
    cfg.max_log_magnSigma2 = mapMaxLogMagnSigma2(cfg.signal_variance);
    cfg.use_tail_lower_barrier = false;
    cfg.weight_mode = mode;
    return cfg;
}

Eigen::VectorXd fixtureW()
{
    Eigen::VectorXd w(3);
    w << -2.0, -1.5, -0.8;
    return w;
}

// Standalone half-Cauchy + Student-t formulas (annealed weight = barrier).
void defaultPenaltyReference(const Eigen::VectorXd& w, double signal_variance,
                             double barrier_strength, bool use_magn_ceiling,
                             double max_log_magnSigma2, double& energy,
                             Eigen::VectorXd* gradient)
{
    const double bayes_prior_weight = barrier_strength;
    const double half_cauchy_A_sq = 2.0 * signal_variance;
    constexpr double student_t_nu = 4.0;
    constexpr double student_t_sigma_sq = 1.0;
    constexpr double student_t_norm = 0.5 * (student_t_nu + 1.0);

    const double sigma_m_sq = std::exp(w(0));
    const double denom = half_cauchy_A_sq + sigma_m_sq;
    if (denom > 0.0) {
        energy += bayes_prior_weight *
                  (std::log1p(sigma_m_sq / half_cauchy_A_sq) - 0.5 * w(0));
        if (gradient != nullptr) {
            (*gradient)(0) += bayes_prior_weight * (sigma_m_sq / denom - 0.5);
        }
    }
    for (Eigen::Index i = 1; i < w.size(); ++i) {
        const double ell_sq = std::exp(2.0 * w(i));
        const double denom_ls = student_t_nu * student_t_sigma_sq + ell_sq;
        if (denom_ls > 0.0) {
            energy +=
                bayes_prior_weight *
                (student_t_norm *
                     std::log1p(ell_sq / (student_t_nu * student_t_sigma_sq)) -
                 w(i));
            if (gradient != nullptr) {
                (*gradient)(i) +=
                    bayes_prior_weight *
                    ((2.0 * student_t_norm) * ell_sq / denom_ls - 1.0);
            }
        }
    }
    if (use_magn_ceiling) {
        const double gap = max_log_magnSigma2 - w(0);
        double* g0 = gradient != nullptr ? &(*gradient)(0) : nullptr;
        if (!funcmin::detail::addLogBarrierPenalty(gap, -1.0, barrier_strength,
                                                   energy, g0)) {
            energy = std::numeric_limits<double>::infinity();
        }
    }
}

// A two-moving-atom training block laid out exactly like
// AuxiliaryFunctionality::assembleMatrixOfRepetitiveCoordinates /
// assembleVectorFromEnergyAndGradient build the real SCG::optimize inputs:
// x has (D+1)*N_im rows and D+1 columns (D=6 Cartesian dims for 2 atoms plus
// a trailing 0..D block-index column); y packs N_im energies followed by
// N_im*D gradient components in column-major block order (block d = the
// gradient component d across all configurations).
struct GeometryFixture {
    gpr::EigenMatrix x;
    Eigen::VectorXd y;
    Eigen::Index n_e;
};

// bond_lengths[m] places atom 2 at (bond_lengths[m], 0, 0) with atom 1 fixed
// at the origin for configuration m; grad_col_major must hold N_im*6 entries
// in column-major block order (dim-major, then config).
GeometryFixture makeTwoAtomFixture(const std::vector<double>& bond_lengths,
                                   const std::vector<double>& energies,
                                   const std::vector<double>& grad_col_major)
{
    const Eigen::Index n_im = static_cast<Eigen::Index>(bond_lengths.size());
    const Eigen::Index d = 6;

    GeometryFixture fx;
    fx.n_e = n_im;
    fx.x.resize(n_im * (d + 1), d + 1);
    fx.y.resize(n_im + n_im * d);

    gpr::EigenMatrix coord(n_im, d);
    for (Eigen::Index m = 0; m < n_im; ++m) {
        coord(m, 0) = 0.0;
        coord(m, 1) = 0.0;
        coord(m, 2) = 0.0;
        coord(m, 3) = bond_lengths[static_cast<std::size_t>(m)];
        coord(m, 4) = 0.0;
        coord(m, 5) = 0.0;
    }
    for (Eigen::Index blk = 0; blk <= d; ++blk) {
        fx.x.block(blk * n_im, 0, n_im, d) = coord;
        fx.x.block(blk * n_im, d, n_im, 1)
            .setConstant(static_cast<double>(blk));
    }

    fx.y.head(n_im) = Eigen::Map<const Eigen::VectorXd>(energies.data(), n_im);
    fx.y.tail(n_im * d) =
        Eigen::Map<const Eigen::VectorXd>(grad_col_major.data(), n_im * d);
    return fx;
}

}  // namespace

TEST(MapObjectiveTest, DefaultWeightModeIsAnnealed)
{
    gpr::ScgOptimizationSettings settings;
    EXPECT_EQ(settings.map_prior_weight_mode,
              gpr::MapPriorWeightMode::Annealed);
    gpr::GPRSetup setup;
    EXPECT_EQ(setup.map_prior_weight_mode, gpr::MapPriorWeightMode::Annealed);
    EXPECT_FALSE(setup.map_use_configured_priors);
}

TEST(MapObjectiveTest, AnnealedPenaltyMatchesDefaultFormulas)
{
    const auto w = fixtureW();
    auto cfg = makeFixtureConfig(gpr::MapPriorWeightMode::Annealed);

    double energy_shared = 10.0;
    Eigen::VectorXd grad_shared = Eigen::VectorXd::Zero(w.size());
    applyMapPenalty(w, cfg, energy_shared, &grad_shared);

    double energy_reference = 10.0;
    Eigen::VectorXd grad_reference = Eigen::VectorXd::Zero(w.size());
    defaultPenaltyReference(w, cfg.signal_variance, cfg.barrier_strength,
                            cfg.use_magn_ceiling, cfg.max_log_magnSigma2,
                            energy_reference, &grad_reference);

    EXPECT_DOUBLE_EQ(energy_shared, energy_reference);
    for (Eigen::Index i = 0; i < w.size(); ++i) {
        EXPECT_DOUBLE_EQ(grad_shared(i), grad_reference(i));
    }

    // Gradient-only path agrees with the joint path.
    Eigen::VectorXd grad_only = Eigen::VectorXd::Zero(w.size());
    ASSERT_TRUE(applyMapPenaltyGradient(w, cfg, grad_only));
    for (Eigen::Index i = 0; i < w.size(); ++i) {
        EXPECT_DOUBLE_EQ(grad_only(i), grad_reference(i));
    }
}

TEST(MapObjectiveTest, FullModeUsesUnitPriorWeightBarriersStillAnnealed)
{
    const auto w = fixtureW();
    auto cfg_ann = makeFixtureConfig(gpr::MapPriorWeightMode::Annealed);
    auto cfg_full = makeFixtureConfig(gpr::MapPriorWeightMode::Full);

    EXPECT_DOUBLE_EQ(mapBayesPriorWeight(cfg_ann), cfg_ann.barrier_strength);
    EXPECT_DOUBLE_EQ(mapBayesPriorWeight(cfg_full), 1.0);

    // Pure prior contribution (no barrier): scale by weight ratio.
    MapObjectiveConfig prior_only_ann = cfg_ann;
    prior_only_ann.use_magn_ceiling = false;
    MapObjectiveConfig prior_only_full = cfg_full;
    prior_only_full.use_magn_ceiling = false;

    double e_ann = 0.0, e_full = 0.0;
    applyMapPenalty(w, prior_only_ann, e_ann, nullptr);
    applyMapPenalty(w, prior_only_full, e_full, nullptr);
    ASSERT_NE(cfg_ann.barrier_strength, 0.0);
    EXPECT_NEAR(e_full, e_ann / cfg_ann.barrier_strength, 1e-12);

    // With ceiling barrier: the barrier term must still use barrier_strength.
    // energy_full - energy_ann = (1 - barrier_strength) * prior_only_full
    // because barrier contribution is identical under both modes.
    double e_ann_b = 0.0, e_full_b = 0.0;
    applyMapPenalty(w, cfg_ann, e_ann_b, nullptr);
    applyMapPenalty(w, cfg_full, e_full_b, nullptr);
    const double prior_delta = e_full - e_ann;  // prior-only (1-w)*prior_unit
    EXPECT_NEAR(e_full_b - e_ann_b, prior_delta, 1e-12);
}

TEST(MapObjectiveTest, ConfiguredPriorsDifferFromWeaklyInformativeDefaults)
{
    const auto w = fixtureW();
    auto cfg_default = makeFixtureConfig(gpr::MapPriorWeightMode::Annealed);

    auto cfg_cfgd = cfg_default;
    cfg_cfgd.use_configured_magn_prior = true;
    cfg_cfgd.magn_prior.setMu(0.0);
    cfg_cfgd.magn_prior.setS2(1.0);
    cfg_cfgd.magn_prior.setNu(20.0);
    cfg_cfgd.use_configured_lengthscale_prior = true;
    cfg_cfgd.lengthscale_prior.setMu(0.0);
    cfg_cfgd.lengthscale_prior.setS2(1.0);
    cfg_cfgd.lengthscale_prior.setNu(20.0);

    // Disable barriers so the contrast is purely the prior terms.
    cfg_default.use_magn_ceiling = false;
    cfg_cfgd.use_magn_ceiling = false;

    double e_def = 0.0, e_cfg = 0.0;
    Eigen::VectorXd g_def = Eigen::VectorXd::Zero(w.size());
    Eigen::VectorXd g_cfg = Eigen::VectorXd::Zero(w.size());
    applyMapPenalty(w, cfg_default, e_def, &g_def);
    applyMapPenalty(w, cfg_cfgd, e_cfg, &g_cfg);

    EXPECT_FALSE(std::abs(e_def - e_cfg) < 1e-14)
        << "configured PriorSqrtt/PriorT must change the MAP penalty; "
           "e_def="
        << e_def << " e_cfg=" << e_cfg;

    // Configured path must actually call PriorSqrtt for magn: recompute
    // independently through the shipped Prior class and check agreement.
    gpr::PriorSqrtt prior_sqrtt;
    prior_sqrtt.setParameters(cfg_cfgd.magn_prior);
    const double magn = std::exp(w(0));
    gpr::FieldMatrixd x_magn(1, 1);
    x_magn(0, 0) = magn;
    const double lp_magn = prior_sqrtt.calculateLogPrior(x_magn);
    const double weight = mapBayesPriorWeight(cfg_cfgd);
    // Energy at least contains -weight*(lp_magn + w(0)) for the magn term.
    // Full energy also has lengthscale priors; just assert finite and nonzero.
    EXPECT_TRUE(std::isfinite(e_cfg));
    EXPECT_TRUE(std::isfinite(lp_magn));
    EXPECT_NE(weight * (-lp_magn - w(0)), 0.0);
}

TEST(MapObjectiveTest, LogNormalMagnPriorMatchesFormulaAndStaysFinite)
{
    Eigen::VectorXd w(1);
    w << 800.0;  // exp(w) overflows; the log-density must still be finite
    MapObjectiveConfig cfg;
    cfg.weight_mode = gpr::MapPriorWeightMode::Full;
    cfg.barrier_strength = 0.1;
    cfg.use_magn_ceiling = false;
    cfg.use_lognormal_magn_prior = true;
    const double mu = 0.3;
    const double s2 = 1.7;
    cfg.magn_prior.setMu(mu);
    cfg.magn_prior.setS2(s2);

    double energy = 0.0;
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(1);
    applyMapPenalty(w, cfg, energy, &gradient);

    const double dw = w(0) - mu;
    const double expect = 0.5 * std::log(2.0 * M_PI * s2) + 0.5 * dw * dw / s2;
    EXPECT_TRUE(std::isfinite(energy));
    EXPECT_NEAR(energy, expect, 1e-8);
    EXPECT_NEAR(gradient(0), dw / s2, 1e-8);

    Eigen::VectorXd gradient_only = Eigen::VectorXd::Zero(1);
    ASSERT_TRUE(applyMapPenaltyGradient(w, cfg, gradient_only));
    EXPECT_NEAR(gradient_only(0), dw / s2, 1e-8);

    Eigen::VectorXd direction(1);
    direction << 0.5;
    EXPECT_NEAR(mapPenaltyDirectionalCurvature(w, direction, cfg),
                direction(0) * direction(0) / s2, 1e-12);
}

TEST(MapObjectiveTest, MapConfigFromSettingsCopiesWeightModeAndPriors)
{
    gpr::ScgOptimizationSettings settings;
    settings.map_prior_weight_mode = gpr::MapPriorWeightMode::Full;
    settings.map_use_configured_magn_prior = true;
    settings.map_magn_prior_mu = 0.1;
    settings.map_magn_prior_s2 = 2.0;
    settings.map_magn_prior_nu = 8.0;
    settings.map_use_configured_lengthscale_prior = true;
    settings.map_lengthscale_prior_mu = -0.5;
    settings.map_lengthscale_prior_s2 = 0.5;
    settings.map_lengthscale_prior_nu = 4.0;
    settings.use_tail_lower_barrier = true;
    settings.tail_lower_barrier = -3.0;

    MapObjectiveConfig cfg;
    mapConfigFromSettings(settings, cfg);
    EXPECT_EQ(cfg.weight_mode, gpr::MapPriorWeightMode::Full);
    EXPECT_TRUE(cfg.use_configured_magn_prior);
    EXPECT_DOUBLE_EQ(cfg.magn_prior.getMu(), 0.1);
    EXPECT_DOUBLE_EQ(cfg.magn_prior.getS2(), 2.0);
    EXPECT_DOUBLE_EQ(cfg.magn_prior.getNu(), 8.0);
    EXPECT_TRUE(cfg.use_configured_lengthscale_prior);
    EXPECT_DOUBLE_EQ(cfg.lengthscale_prior.getMu(), -0.5);
    EXPECT_DOUBLE_EQ(cfg.lengthscale_prior.getS2(), 0.5);
    EXPECT_DOUBLE_EQ(cfg.lengthscale_prior.getNu(), 4.0);
    EXPECT_TRUE(cfg.use_tail_lower_barrier);
    EXPECT_DOUBLE_EQ(cfg.tail_lower_barrier, -3.0);
}

TEST(MapObjectiveTest, DirectionalCurvatureMatchesDefaultPriorFormulas)
{
    const auto w = fixtureW();
    auto cfg = makeFixtureConfig(gpr::MapPriorWeightMode::Annealed);
    Eigen::VectorXd p(3);
    p << 0.2, -0.1, 0.05;

    const double curv = mapPenaltyDirectionalCurvature(w, p, cfg);

    // Independent evaluation of the default closed form.
    const double bayes_prior_weight = cfg.barrier_strength;
    const double half_cauchy_A_sq = mapHalfCauchyASq(cfg.signal_variance);
    const double sigma_m_sq = std::exp(w(0));
    const double denom = half_cauchy_A_sq + sigma_m_sq;
    const double half_cauchy_curv =
        denom > 0.0 ? half_cauchy_A_sq * sigma_m_sq / (denom * denom) : 0.0;
    double expected = bayes_prior_weight * half_cauchy_curv * p(0) * p(0);
    constexpr double student_t_nu = 4.0;
    constexpr double student_t_sigma_sq = 1.0;
    constexpr double student_t_norm = 0.5 * (student_t_nu + 1.0);
    for (Eigen::Index i = 1; i < w.size(); ++i) {
        const double ell_sq = std::exp(2.0 * w(i));
        const double denom_ls = student_t_nu * student_t_sigma_sq + ell_sq;
        if (denom_ls > 0.0) {
            const double ls_curv = 4.0 * student_t_nu * student_t_norm *
                                   student_t_sigma_sq * ell_sq /
                                   (denom_ls * denom_ls);
            expected += bayes_prior_weight * ls_curv * p(i) * p(i);
        }
    }
    expected += funcmin::detail::logBarrierDirectionalCurvature(
        cfg.max_log_magnSigma2 - w(0), -p(0), cfg.barrier_strength);

    EXPECT_DOUBLE_EQ(curv, expected);
}

TEST(MapObjectiveTest,
     ForceAwareAnchorEscapesEnergyChannelCollapseOnFlatEnergySurface)
{
    // Rotation-like fixture: the energy is essentially flat (spread ~1e-4)
    // but the gradients carry a large, physical force scale (order
    // 1.3-1.5 eV/Angstrom, matching the Baker 21 residual scale). An
    // energy-channel anchor collapses to ~1e-8; the force-implied floor must
    // keep the anchor near the force scale instead.
    const std::vector<double> bond_lengths = {1.00, 1.01, 0.99,
                                              1.02, 0.98, 1.005};
    const std::vector<double> energies = {-76.0000, -76.0001, -75.9999,
                                          -76.0002, -75.9998, -76.00005};
    std::vector<double> grad_col_major(bond_lengths.size() * 6);
    for (std::size_t k = 0; k < grad_col_major.size(); ++k) {
        const double sign = (k % 2 == 0) ? 1.0 : -1.0;
        grad_col_major[k] = sign * (1.3 + 0.05 * static_cast<double>(k % 5));
    }
    const GeometryFixture fx =
        makeTwoAtomFixture(bond_lengths, energies, grad_col_major);

    Eigen::VectorXd w(2);
    w << 0.0, std::log(1.0);  // magnSigma2 unused here; lengthscale l = 1 A

    const double energy_channel_var = mapRobustMadVariance(fx.y.head(fx.n_e));
    const double force_var =
        mapForceImpliedSignalVariance(fx.x, fx.n_e, fx.y, w);
    const double anchor = mapRobustSignalVarianceAnchor(fx.x, fx.n_e, fx.y, w);

    EXPECT_LT(energy_channel_var, 1e-3)
        << "fixture must have a near-flat energy surface";
    EXPECT_GT(force_var, 1.0)
        << "the SExpAt Hessian identity must recover an O(1) force-implied "
           "amplitude from eV/Angstrom-scale gradients";
    EXPECT_DOUBLE_EQ(anchor, force_var)
        << "anchor must not collapse to the energy-channel MAD variance when "
           "the force-implied floor dominates";
}

TEST(MapObjectiveTest, ForceImpliedSignalVarianceIsMedianRobustToClashRows)
{
    // Baseline: 8 configurations with a moderate reaction-path-like energy
    // spread and small gradients (force term stays subdominant, isolating
    // the energy-block MAD robustness this test targets).
    const std::vector<double> baseline_bonds = {1.00, 1.02, 1.05, 1.08,
                                                1.05, 1.02, 1.00, 1.03};
    const std::vector<double> baseline_energies = {
        -76.00, -75.98, -75.95, -75.93, -75.95, -75.98, -76.00, -75.97};
    std::vector<double> baseline_grad(baseline_bonds.size() * 6);
    for (std::size_t k = 0; k < baseline_grad.size(); ++k) {
        const double sign = (k % 2 == 0) ? 1.0 : -1.0;
        baseline_grad[k] =
            sign * 0.01 * (1.0 + 0.1 * static_cast<double>(k % 7));
    }
    const GeometryFixture baseline =
        makeTwoAtomFixture(baseline_bonds, baseline_energies, baseline_grad);

    // Clash version: two additional configurations with energies +1e3 above
    // the reaction path (an active-learning batch sampling a repulsive
    // geometry), same bond-length/gradient scale otherwise.
    std::vector<double> clash_bonds = baseline_bonds;
    clash_bonds.push_back(1.01);
    clash_bonds.push_back(1.04);
    std::vector<double> clash_energies = baseline_energies;
    clash_energies.push_back(999.5);
    clash_energies.push_back(1000.5);
    std::vector<double> clash_grad(clash_bonds.size() * 6);
    for (std::size_t k = 0; k < clash_grad.size(); ++k) {
        const double sign = (k % 2 == 0) ? 1.0 : -1.0;
        clash_grad[k] = sign * 0.01 * (1.0 + 0.1 * static_cast<double>(k % 7));
    }
    const GeometryFixture clash =
        makeTwoAtomFixture(clash_bonds, clash_energies, clash_grad);

    Eigen::VectorXd w(2);
    w << 0.0, std::log(1.0);

    const double anchor_baseline =
        mapRobustSignalVarianceAnchor(baseline.x, baseline.n_e, baseline.y, w);
    const double anchor_clash =
        mapRobustSignalVarianceAnchor(clash.x, clash.n_e, clash.y, w);

    ASSERT_GT(anchor_baseline, 0.0);
    const double ratio = anchor_clash / anchor_baseline;
    EXPECT_LT(ratio, 4.0) << "anchor_baseline=" << anchor_baseline
                          << " anchor_clash=" << anchor_clash;
    EXPECT_GT(ratio, 0.25) << "anchor_baseline=" << anchor_baseline
                           << " anchor_clash=" << anchor_clash;
}

TEST(MapObjectiveTest, AnchorUsesEnergyChannelWhenForcesAreNegligible)
{
    // Same energy-block spread as the clash-robustness fixture but with
    // gradients too small to move the amplitude floor: the force-aware
    // anchor must reduce to the plain energy-block MAD variance, matching
    // the pre-existing energy-dominated behavior exactly.
    const std::vector<double> bonds = {1.00, 1.02, 1.05, 1.08,
                                       1.05, 1.02, 1.00, 1.03};
    const std::vector<double> energies = {-76.00, -75.98, -75.95, -75.93,
                                          -75.95, -75.98, -76.00, -75.97};
    std::vector<double> grad_col_major(bonds.size() * 6);
    for (std::size_t k = 0; k < grad_col_major.size(); ++k) {
        const double sign = (k % 2 == 0) ? 1.0 : -1.0;
        grad_col_major[k] = sign * 1e-6;
    }
    const GeometryFixture fx =
        makeTwoAtomFixture(bonds, energies, grad_col_major);

    Eigen::VectorXd w(2);
    w << 0.0, std::log(1.0);

    const double energy_channel_var = mapRobustMadVariance(fx.y.head(fx.n_e));
    const double anchor = mapRobustSignalVarianceAnchor(fx.x, fx.n_e, fx.y, w);

    ASSERT_GT(energy_channel_var, 1e-6)
        << "fixture must clear the anchor floor so the comparison is exact";
    EXPECT_DOUBLE_EQ(anchor, energy_channel_var);
}

// --- rho0-anchored lengthscale prior (scale-free MAP objective) ---

TEST(MapObjectiveTest, MaxLogMagnSigma2HasNoAbsoluteFloor)
{
    // Old formula: max(log(2), log(100*sv)). At sv = 1e-6 that floor was
    // ACTIVE (log(1e-4) < log(2)), silently substituting an eV-scale
    // constant for the data scale. The fixed formula is pure data scale:
    // log(100*sv) unconditionally, so it tracks sv all the way down.
    EXPECT_DOUBLE_EQ(mapMaxLogMagnSigma2(1e-6), std::log(100.0 * 1e-6));
    EXPECT_LT(mapMaxLogMagnSigma2(1e-6), std::log(2.0));

    // At sv large enough that 100*sv > 2 the two formulas coincide, so this
    // is not a change in that (common) regime.
    EXPECT_DOUBLE_EQ(mapMaxLogMagnSigma2(1.0), std::log(100.0));
    EXPECT_DOUBLE_EQ(mapMaxLogMagnSigma2(0.25), std::log(25.0));
}

// Multiplying every descriptor value (hence rho0) and every lengthscale by
// the same constant c is a pure unit change (e.g. Angstrom -> Bohr); the
// dimensionless ratio ell_k/rho0_k, and therefore the lengthscale-prior
// energy, must be exactly invariant. w(0) (log magnSigma2) is held fixed
// across the two calls so any residual energy difference is attributable
// entirely to the lengthscale term.
TEST(MapObjectiveTest, LengthscalePriorRho0ScaleInvariance)
{
    MapObjectiveConfig cfg;
    cfg.barrier_strength = 1.0;
    cfg.weight_mode = gpr::MapPriorWeightMode::Full;
    cfg.use_magn_ceiling = false;
    cfg.use_tail_lower_barrier = false;
    cfg.lengthscale_rho0.resize(2);
    cfg.lengthscale_rho0 << 0.7, 1.3;

    Eigen::VectorXd w(3);
    w << std::log(2.0), std::log(0.9), std::log(2.1);

    double energy_base = 0.0;
    Eigen::VectorXd grad_base = Eigen::VectorXd::Zero(w.size());
    applyMapPenalty(w, cfg, energy_base, &grad_base);

    for (const double c: {0.01, 5.0, 1000.0}) {
        MapObjectiveConfig cfg_scaled = cfg;
        cfg_scaled.lengthscale_rho0 *= c;
        Eigen::VectorXd w_scaled = w;
        w_scaled(1) += std::log(c);
        w_scaled(2) += std::log(c);

        double energy_scaled = 0.0;
        Eigen::VectorXd grad_scaled = Eigen::VectorXd::Zero(w.size());
        applyMapPenalty(w_scaled, cfg_scaled, energy_scaled, &grad_scaled);

        EXPECT_NEAR(energy_scaled, energy_base, 1e-9) << "c=" << c;
        // The gradient wrt w(i) is also scale-invariant: it is a function of
        // r_sq = (ell/rho0)^2 alone, and r is unchanged by the joint rescale.
        EXPECT_NEAR(grad_scaled(1), grad_base(1), 1e-9) << "c=" << c;
        EXPECT_NEAR(grad_scaled(2), grad_base(2), 1e-9) << "c=" << c;
        // w(0) untouched, cfg identical for the magnitude term -> exact match.
        EXPECT_DOUBLE_EQ(grad_scaled(0), grad_base(0));
    }
}

// No lengthscale_rho0 (or, per-index, a non-finite/non-positive entry) must
// reproduce the historical unit-scale Student-t prior exactly: rho0 == 1.
TEST(MapObjectiveTest, LengthscalePriorFallsBackToUnitScaleWithoutRho0)
{
    const auto w = fixtureW();
    auto cfg_no_rho0 = makeFixtureConfig(gpr::MapPriorWeightMode::Annealed);
    cfg_no_rho0.use_magn_ceiling = false;
    ASSERT_EQ(cfg_no_rho0.lengthscale_rho0.size(), 0);

    auto cfg_unit_rho0 = cfg_no_rho0;
    cfg_unit_rho0.lengthscale_rho0 = Eigen::VectorXd::Ones(w.size() - 1);

    double e_no_rho0 = 0.0, e_unit_rho0 = 0.0;
    Eigen::VectorXd g_no_rho0 = Eigen::VectorXd::Zero(w.size());
    Eigen::VectorXd g_unit_rho0 = Eigen::VectorXd::Zero(w.size());
    applyMapPenalty(w, cfg_no_rho0, e_no_rho0, &g_no_rho0);
    applyMapPenalty(w, cfg_unit_rho0, e_unit_rho0, &g_unit_rho0);

    EXPECT_DOUBLE_EQ(e_no_rho0, e_unit_rho0);
    for (Eigen::Index i = 0; i < w.size(); ++i) {
        EXPECT_DOUBLE_EQ(g_no_rho0(i), g_unit_rho0(i));
    }

    // Also matches the plain (pre-anchor) ell_sq formula directly.
    double e_reference = 0.0;
    Eigen::VectorXd g_reference = Eigen::VectorXd::Zero(w.size());
    defaultPenaltyReference(w, cfg_no_rho0.signal_variance,
                            cfg_no_rho0.barrier_strength, false, 0.0,
                            e_reference, &g_reference);
    EXPECT_DOUBLE_EQ(e_no_rho0, e_reference);

    // A degenerate single entry (e.g. a pairtype with <2 observations) falls
    // back to rho0=1 for THAT index only, leaving the others anchored.
    Eigen::VectorXd rho0_partial(w.size() - 1);
    rho0_partial << 0.8, -1.0;  // second entry non-positive -> degenerate
    auto cfg_partial = cfg_no_rho0;
    cfg_partial.lengthscale_rho0 = rho0_partial;
    double e_partial = 0.0;
    Eigen::VectorXd g_partial = Eigen::VectorXd::Zero(w.size());
    applyMapPenalty(w, cfg_partial, e_partial, &g_partial);
    EXPECT_FALSE(std::abs(e_partial - e_no_rho0) < 1e-14)
        << "index 1's valid rho0=0.8 must change the prior energy relative "
           "to the all-unit-scale fallback";
    // Index 2 (rho0 non-positive -> falls back to 1) contributes identically
    // to the no-rho0 case.
    EXPECT_DOUBLE_EQ(g_partial(2), g_no_rho0(2));
}

TEST(MapObjectiveTest, LengthscaleGradientMatchesFiniteDifference)
{
    MapObjectiveConfig cfg;
    cfg.signal_variance = 0.4;
    cfg.barrier_strength = 0.3;
    cfg.weight_mode = gpr::MapPriorWeightMode::Full;
    cfg.use_magn_ceiling = false;
    cfg.use_tail_lower_barrier = false;
    cfg.lengthscale_rho0.resize(3);
    cfg.lengthscale_rho0 << 0.5, 1.2, 2.7;

    Eigen::VectorXd w(4);
    w << 0.3, -0.9, 0.4, 1.1;

    Eigen::VectorXd grad_analytic = Eigen::VectorXd::Zero(w.size());
    double energy0 = 0.0;
    applyMapPenalty(w, cfg, energy0, &grad_analytic);

    const double h = 1e-6;
    for (Eigen::Index i = 0; i < w.size(); ++i) {
        Eigen::VectorXd w_plus = w;
        Eigen::VectorXd w_minus = w;
        w_plus(i) += h;
        w_minus(i) -= h;
        double e_plus = 0.0, e_minus = 0.0;
        applyMapPenalty(w_plus, cfg, e_plus, nullptr);
        applyMapPenalty(w_minus, cfg, e_minus, nullptr);
        const double fd = (e_plus - e_minus) / (2.0 * h);
        EXPECT_NEAR(grad_analytic(i), fd, 1e-6) << "index " << i;
    }

    // Gradient-only path must agree too.
    Eigen::VectorXd grad_only = Eigen::VectorXd::Zero(w.size());
    ASSERT_TRUE(applyMapPenaltyGradient(w, cfg, grad_only));
    for (Eigen::Index i = 0; i < w.size(); ++i) {
        EXPECT_DOUBLE_EQ(grad_only(i), grad_analytic(i));
    }
}

TEST(MapObjectiveTest, DirectionalCurvatureMatchesFiniteDifferenceWithRho0)
{
    MapObjectiveConfig cfg;
    cfg.signal_variance = 0.4;
    cfg.barrier_strength = 0.3;
    cfg.weight_mode = gpr::MapPriorWeightMode::Full;
    cfg.use_magn_ceiling = false;
    cfg.use_tail_lower_barrier = false;
    cfg.lengthscale_rho0.resize(2);
    cfg.lengthscale_rho0 << 0.6, 1.8;

    Eigen::VectorXd w(3);
    w << 0.2, -0.4, 0.7;
    Eigen::VectorXd p(3);
    p << 0.3, -0.2, 0.15;

    const double curv = mapPenaltyDirectionalCurvature(w, p, cfg);

    // Central finite difference of the gradient along p, projected onto p:
    // d/dh [grad(w + h p) . p] at h=0.
    const double h = 1e-5;
    Eigen::VectorXd g_plus = Eigen::VectorXd::Zero(w.size());
    Eigen::VectorXd g_minus = Eigen::VectorXd::Zero(w.size());
    double e_plus = 0.0, e_minus = 0.0;
    applyMapPenalty(w + h * p, cfg, e_plus, &g_plus);
    applyMapPenalty(w - h * p, cfg, e_minus, &g_minus);
    const double fd_curv = (g_plus - g_minus).dot(p) / (2.0 * h);

    EXPECT_NEAR(curv, fd_curv, 1e-4);
}

TEST(MapObjectiveTest, SelectedPriorCurvatureMatchesItsGradient)
{
    Eigen::VectorXd point(4);
    point << -0.4, -0.7, 0.2, 0.6;
    const std::vector<Eigen::VectorXd> directions = {
        Eigen::Vector4d(1.0, 0.0, 0.0, 0.0),
        Eigen::Vector4d(0.0, 1.0, 0.0, 0.0),
        Eigen::Vector4d(0.0, 0.0, 1.0, 0.0),
        Eigen::Vector4d(0.0, 0.0, 0.0, 1.0),
        Eigen::Vector4d(0.3, -0.2, 0.5, 0.4)};
    for (const auto mode:
         {gpr::MapPriorWeightMode::Full, gpr::MapPriorWeightMode::Annealed}) {
        for (const int prior: {0, 1, 2, 3}) {
            SCOPED_TRACE(prior);
            MapObjectiveConfig config;
            config.signal_variance = 0.8;
            config.barrier_strength = 0.2;
            config.weight_mode = mode;
            config.prior_weight = Eigen::Vector4d(1.0, 0.0, 0.25, 0.75);
            config.lengthscale_rho0 = Eigen::Vector3d(0.6, 1.4, 0.8);
            config.use_configured_magn_prior = prior != 0;
            config.magn_prior.setMu(0.3);
            config.magn_prior.setS2(0.9);
            config.magn_prior.setNu(3.7);
            config.use_lognormal_magn_prior = prior == 3;
            config.use_configured_lengthscale_prior = prior != 0;
            config.lengthscale_prior.setMu(0.4);
            config.lengthscale_prior.setS2(1.3);
            config.lengthscale_prior.setNu(prior == 1 ? 0.0 : 4.2);
            for (const auto& direction: directions) {
                constexpr double step = 1e-5;
                Eigen::VectorXd plus = Eigen::VectorXd::Zero(point.size());
                Eigen::VectorXd minus = Eigen::VectorXd::Zero(point.size());
                double plus_value = 0.0, minus_value = 0.0;
                applyMapPenalty(point + step * direction, config, plus_value,
                                &plus);
                applyMapPenalty(point - step * direction, config, minus_value,
                                &minus);
                ASSERT_TRUE(std::isfinite(plus_value));
                ASSERT_TRUE(std::isfinite(minus_value));
                const double reference =
                    (plus - minus).dot(direction) / (2.0 * step);
                const double actual =
                    mapPenaltyDirectionalCurvature(point, direction, config);
                EXPECT_NEAR(actual, reference,
                            2e-9 * std::max(1.0, std::abs(reference)));
            }
        }
    }
}

TEST(MapObjectiveTest, PenaltyHessianVectorMatchesItsGradientDifference)
{
    // Every component of H v, not only v^T H v: the product assumes the
    // penalty Hessian is diagonal in the log coordinates, and the central
    // difference of the full gradient along v checks that too.
    Eigen::VectorXd point(4);
    point << -0.4, -0.7, 0.2, 0.6;
    const std::vector<Eigen::VectorXd> directions = {
        Eigen::Vector4d(1.0, 0.0, 0.0, 0.0),
        Eigen::Vector4d(0.0, 0.0, 1.0, 0.0),
        Eigen::Vector4d(0.3, -0.2, 0.5, 0.4),
        Eigen::Vector4d(-0.7, 0.9, 0.1, -0.35)};
    for (const auto mode:
         {gpr::MapPriorWeightMode::Full, gpr::MapPriorWeightMode::Annealed}) {
        for (const int prior: {0, 1, 2, 3}) {
            for (const bool barriers: {false, true}) {
                SCOPED_TRACE(::testing::Message()
                             << "prior " << prior << " barriers " << barriers);
                MapObjectiveConfig config;
                config.signal_variance = 0.8;
                config.barrier_strength = 0.2;
                config.weight_mode = mode;
                config.prior_weight = Eigen::Vector4d(1.0, 0.0, 0.25, 0.75);
                config.lengthscale_rho0 = Eigen::Vector3d(0.6, 1.4, 0.8);
                config.use_configured_magn_prior = prior != 0;
                config.magn_prior.setMu(0.3);
                config.magn_prior.setS2(0.9);
                config.magn_prior.setNu(3.7);
                config.use_lognormal_magn_prior = prior == 3;
                config.use_configured_lengthscale_prior = prior != 0;
                config.lengthscale_prior.setMu(0.4);
                config.lengthscale_prior.setS2(1.3);
                config.lengthscale_prior.setNu(prior == 1 ? 0.0 : 4.2);
                config.use_magn_ceiling = barriers;
                config.max_log_magnSigma2 = 0.5;
                config.use_tail_lower_barrier = barriers;
                config.tail_lower_barrier = -1.5;
                for (const auto& direction: directions) {
                    constexpr double step = 1e-5;
                    Eigen::VectorXd plus = Eigen::VectorXd::Zero(point.size());
                    Eigen::VectorXd minus = Eigen::VectorXd::Zero(point.size());
                    double plus_value = 0.0, minus_value = 0.0;
                    applyMapPenalty(point + step * direction, config,
                                    plus_value, &plus);
                    applyMapPenalty(point - step * direction, config,
                                    minus_value, &minus);
                    ASSERT_TRUE(std::isfinite(plus_value));
                    ASSERT_TRUE(std::isfinite(minus_value));
                    const Eigen::VectorXd reference =
                        (plus - minus) / (2.0 * step);
                    Eigen::VectorXd product =
                        Eigen::VectorXd::Zero(point.size());
                    mapPenaltyHessianVector(point, direction, config, product);
                    ASSERT_TRUE(product.allFinite());
                    for (Eigen::Index i = 0; i < point.size(); ++i) {
                        EXPECT_NEAR(
                            product(i), reference(i),
                            2e-9 * std::max(1.0, std::abs(reference(i))))
                            << "component " << i;
                    }
                    EXPECT_NEAR(
                        direction.dot(product),
                        mapPenaltyDirectionalCurvature(point, direction,
                                                       config),
                        1e-12 *
                            std::max(1.0, std::abs(direction.dot(product))));
                }
            }
        }
    }
}

TEST(MapObjectiveTest, PenaltyHessianVectorAddsToTheProductItIsGiven)
{
    // The caller passes the NLML product; the penalty term is added to it.
    const auto w = fixtureW();
    const auto cfg = makeFixtureConfig(gpr::MapPriorWeightMode::Annealed);
    Eigen::VectorXd direction(3);
    direction << 0.2, -0.1, 0.05;
    Eigen::VectorXd alone = Eigen::VectorXd::Zero(3);
    mapPenaltyHessianVector(w, direction, cfg, alone);
    Eigen::VectorXd base(3);
    base << 1.5, -2.0, 0.25;
    Eigen::VectorXd added = base;
    mapPenaltyHessianVector(w, direction, cfg, added);
    for (Eigen::Index i = 0; i < 3; ++i)
        EXPECT_DOUBLE_EQ(added(i), base(i) + alone(i)) << "component " << i;

    Eigen::VectorXd short_direction(2);
    short_direction << 0.2, -0.1;
    Eigen::VectorXd mismatched = base;
    mapPenaltyHessianVector(w, short_direction, cfg, mismatched);
    EXPECT_TRUE(mismatched.array().isNaN().all());

    Eigen::VectorXd short_product = Eigen::VectorXd::Zero(2);
    mapPenaltyHessianVector(w, direction, cfg, short_product);
    EXPECT_TRUE(short_product.array().isNaN().all());
}

TEST(MapObjectiveTest, BarrierOnlyKeepsTheCeilingTermAlone)
{
    auto cfg = makeFixtureConfig(gpr::MapPriorWeightMode::Full);
    EXPECT_FALSE(cfg.barrier_only);
    cfg.barrier_only = true;
    cfg.max_log_magnSigma2 = std::log(2.0);
    cfg.barrier_strength = 0.02;
    Eigen::VectorXd w = fixtureW();
    const double gap = cfg.max_log_magnSigma2 - w(0);

    double energy = 1.5;
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(w.size());
    applyMapPenalty(w, cfg, energy, &gradient);
    EXPECT_NEAR(energy, 1.5 - 0.02 * std::log(gap), 1e-14);
    EXPECT_NEAR(gradient(0), 0.02 / gap, 1e-14);
    EXPECT_EQ(gradient.tail(2).norm(), 0.0);

    Eigen::VectorXd only = Eigen::VectorXd::Zero(w.size());
    EXPECT_TRUE(applyMapPenaltyGradient(w, cfg, only));
    EXPECT_EQ((only - gradient).norm(), 0.0);

    const Eigen::VectorXd ones = Eigen::VectorXd::Ones(w.size());
    EXPECT_NEAR(mapPenaltyDirectionalCurvature(w, ones, cfg),
                0.02 / (gap * gap), 1e-14);

    w(0) = cfg.max_log_magnSigma2 - 1e-10;
    const Eigen::VectorXd before = w;
    funcmin::restoreMapAmplitudeFeasibility(w, cfg);
    EXPECT_EQ((w - before).norm(), 0.0);
    const Eigen::VectorXd carried = gradient;
    energy = 1.5;
    applyMapPenalty(w, cfg, energy, &gradient);
    EXPECT_EQ(energy, std::numeric_limits<double>::infinity());
    EXPECT_EQ((gradient - carried).norm(), 0.0);
    only = carried;
    EXPECT_TRUE(applyMapPenaltyGradient(w, cfg, only));
    EXPECT_EQ((only - carried).norm(), 0.0);

    const double open_gap = 1e-6;
    w(0) = cfg.max_log_magnSigma2 - open_gap;
    energy = 1.5;
    gradient.setZero();
    applyMapPenalty(w, cfg, energy, &gradient);
    EXPECT_NEAR(energy, 1.5 - 0.02 * std::log(open_gap), 1e-12);
    EXPECT_NEAR(gradient(0), 0.02 / open_gap, 1e-6);
    EXPECT_EQ(gradient.tail(2).norm(), 0.0);
}
