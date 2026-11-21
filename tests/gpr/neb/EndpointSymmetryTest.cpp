// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../gpr/neb/EndpointSymmetry.h"
#include "../../../gpr/neb/GPNEB.h"
#include "../../../gpr/neb/Session.h"

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();

// London-Eyring-Polanyi-Sato surface of three identical atoms on full
// Cartesian coordinates. Every pair carries the same Morse and Sato
// parameters, so the energy is invariant under every permutation of the atoms
// and every orthogonal map, and A + BC -> AB + C is a degenerate exchange.
std::pair<double, Eigen::VectorXd> symmetricLeps(const Eigen::VectorXd& x)
{
    constexpr double alpha = 1.942, r_e = 0.742, depth = 4.746, sato = 0.05;
    constexpr double overlap = 1.0 / (1.0 + sato);
    constexpr std::array<std::array<int, 2>, 3> pairs{{{0, 1}, {1, 2}, {0, 2}}};
    std::array<double, 3> q{}, dq{}, j{}, dj{}, r{};
    std::array<Eigen::Vector3d, 3> unit;
    for (std::size_t k = 0; k < 3; ++k) {
        const Eigen::Vector3d d =
            x.segment<3>(3 * pairs[k][1]) - x.segment<3>(3 * pairs[k][0]);
        r[k] = d.norm();
        unit[k] = d / r[k];
        const double v = alpha * (r[k] - r_e);
        const double ev = std::exp(-v), e2v = std::exp(-2.0 * v);
        q[k] = overlap * 0.5 * depth * (1.5 * e2v - ev);
        dq[k] = overlap * 0.5 * depth * alpha * (-3.0 * e2v + ev);
        j[k] = overlap * 0.25 * depth * (e2v - 6.0 * ev);
        dj[k] = overlap * 0.25 * depth * alpha * (-2.0 * e2v + 6.0 * ev);
    }
    const double exchange = j[0] * j[0] + j[1] * j[1] + j[2] * j[2] -
                            j[0] * j[1] - j[1] * j[2] - j[0] * j[2];
    const double root = std::sqrt(exchange);
    const double energy = q[0] + q[1] + q[2] - root;
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(9);
    for (std::size_t k = 0; k < 3; ++k) {
        const double others = j[(k + 1) % 3] + j[(k + 2) % 3];
        const double de_dr = dq[k] - 0.5 / root * dj[k] * (2.0 * j[k] - others);
        gradient.segment<3>(3 * pairs[k][1]) += de_dr * unit[k];
        gradient.segment<3>(3 * pairs[k][0]) -= de_dr * unit[k];
    }
    return {energy, gradient};
}

// A bent exchange whose endpoints are images under: swap atoms 0 and 2,
// reflect z, translate by the band length. The operation is an involution.
Eigen::VectorXd bentReactant()
{
    Eigen::VectorXd x(9);
    x << 0.0, 0.0, 0.0, 0.0, 0.25, 3.0, 0.0, 0.25, 3.742;
    return x;
}

Eigen::VectorXd mirror(const Eigen::VectorXd& x)
{
    Eigen::VectorXd y(9);
    const std::array<int, 3> source{2, 1, 0};
    for (int a = 0; a < 3; ++a) {
        y.segment<3>(3 * a) = x.segment<3>(3 * source[a]);
        y(3 * a + 2) = 3.742 - y(3 * a + 2);
    }
    return y;
}

// The size of the rounding in one Procrustes fit of n atoms whose
// coordinates are at most `scale`: a backward-stable 3x3 SVD and a sum of n
// products per entry, each relative error a small multiple of eps.
double procrustesRounding(int n_atoms, double scale)
{
    return 3.0 * n_atoms * kEps * scale;
}

gpr::InputParameters threeAtomParams()
{
    gpr::InputParameters params;
    params.gp_sigma2.value = 1e-5;
    params.jitter_sigma2.value = 1e-4;
    params.sigma2.value = 1e-7;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.prior_mu.value = 0;
    params.prior_nu.value = 20;
    params.prior_s2.value = 1;
    params.optimization_alg.value = "SCG_opt";
    params.max_iter.value = 0;
    params.tolerance_func.value = 1e-3;
    params.tolerance_sol.value = 1e-3;
    params.lambda_limit.value = 1e16;
    params.lambda.value = 100.0;
    params.check_derivative.value = "false";
    params.es_dist_metric.value = DistanceMetricType::EMD;
    params.fps_metric.value = DistanceMetricType::EMD;
    params.fps_history.value = 5;
    return params;
}

gpr::AtomsConfiguration threeAtomConfig()
{
    gpr::AtomsConfiguration cfg;
    const gpr::Index_t n_atoms = 3;
    cfg.positions.resize(1, 3 * n_atoms);
    cfg.positions.row(0) = bentReactant().transpose();
    cfg.is_frozen.resize(1, n_atoms);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, n_atoms);
    cfg.id << 0, 1, 2;
    cfg.atomicNrs.resize(1, n_atoms);
    cfg.atomicNrs.setConstant(1);
    cfg.type.resize(1, n_atoms);
    cfg.type.setZero();
    cfg.atoms_mov.resize(n_atoms);
    cfg.atoms_mov.type.resize(1, n_atoms);
    cfg.atoms_mov.type.setZero();
    for (gpr::Index_t i = 0; i < n_atoms; ++i)
        gpr::coord::set(cfg.atoms_mov.positions, 0, i,
                        gpr::coord::at(cfg.positions, i));
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

gpr::neb::EndpointSymmetry bentSymmetry()
{
    return gpr::neb::endpointSymmetryFromPermutation(
        {2, 1, 0}, bentReactant(), mirror(bentReactant()), {1, 1, 1});
}

}  // namespace

TEST(EndpointSymmetryTest, ProcrustesRecoversAnImproperExchange)
{
    const Eigen::VectorXd reactant = bentReactant();
    const Eigen::VectorXd product = mirror(reactant);
    const auto symmetry = bentSymmetry();
    const double tol = procrustesRounding(3, 3.742);
    EXPECT_LE(symmetry.forward_residual, tol);
    EXPECT_LE(symmetry.reverse_residual, tol);
    EXPECT_NEAR(std::abs(symmetry.orthogonal.determinant()), 1.0, tol);
    EXPECT_LE((symmetry.mapPositions(reactant) - product).cwiseAbs().maxCoeff(),
              tol);
    EXPECT_LE((symmetry.mapPositions(product) - reactant).cwiseAbs().maxCoeff(),
              tol);
}

TEST(EndpointSymmetryTest, ProcrustesRecoversAProperRotationOfANonplanarCluster)
{
    // Four like atoms; the product is the reactant relabelled by a 4-cycle
    // and turned by a quarter turn about z, which is not planar, so the fit
    // is unique and must return that rotation.
    Eigen::VectorXd reactant(12);
    reactant << 1.1, 0.2, 0.3, -0.1, 1.3, -0.4, -1.2, -0.3, 0.5, 0.2, -1.4,
        -0.2;
    Eigen::Matrix3d quarter;
    quarter << 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0;
    const std::vector<int> cycle{1, 2, 3, 0};
    Eigen::VectorXd product(12);
    for (int a = 0; a < 4; ++a)
        product.segment<3>(3 * a) =
            quarter * reactant.segment<3>(3 * cycle[a]) +
            Eigen::Vector3d(0.5, -0.25, 2.0);
    const auto symmetry = gpr::neb::endpointSymmetryFromPermutation(
        cycle, reactant, product, {1, 1, 1, 1});
    const double tol = procrustesRounding(4, 2.5);
    EXPECT_LE((symmetry.orthogonal - quarter).cwiseAbs().maxCoeff(), tol);
    EXPECT_LE(symmetry.forward_residual, tol);
    // A 4-cycle is not an involution: the product maps onward, away from the
    // reactant.
    EXPECT_GT(symmetry.reverse_residual, 0.5);
    EXPECT_THROW((void)gpr::neb::requireEndpointSymmetry(
                     cycle, reactant, product, {1, 1, 1, 1}, 0.5),
                 std::invalid_argument);
}

TEST(EndpointSymmetryTest, MappedRowIsAnExactObservationOfAnInvariantSurface)
{
    const auto symmetry = bentSymmetry();
    Eigen::VectorXd x(9);
    x << 0.07, -0.11, 0.2, 0.13, 0.31, 1.9, -0.05, 0.2, 2.8;
    const auto [energy, gradient] = symmetricLeps(x);
    const auto [image_energy, image_gradient] =
        symmetricLeps(symmetry.mapPositions(x));
    const double scale = std::abs(energy) + gradient.norm() * 3.742;
    EXPECT_NEAR(image_energy, energy, 64.0 * kEps * scale);
    EXPECT_LE(
        (symmetry.mapGradient(gradient) - image_gradient).cwiseAbs().maxCoeff(),
        64.0 * kEps * scale);
}

TEST(EndpointSymmetryTest, RefusesOperationsThatAreNotExchangesOfLikeAtoms)
{
    const Eigen::VectorXd reactant = bentReactant();
    const Eigen::VectorXd product = mirror(reactant);
    EXPECT_THROW((void)gpr::neb::endpointSymmetryFromPermutation(
                     {0, 1, 2}, reactant, product, {1, 1, 1}),
                 std::invalid_argument);
    EXPECT_THROW((void)gpr::neb::endpointSymmetryFromPermutation(
                     {2, 2, 0}, reactant, product, {1, 1, 1}),
                 std::invalid_argument);
    EXPECT_THROW((void)gpr::neb::endpointSymmetryFromPermutation(
                     {2, 1, 0}, reactant, product, {8, 1, 1}),
                 std::invalid_argument);
    // The exchange of a reaction that is not degenerate: the mirrored
    // reactant lands far from this product.
    Eigen::VectorXd other = product;
    other(2) += 2.0;
    other(5) += 2.0;
    EXPECT_THROW((void)gpr::neb::requireEndpointSymmetry({2, 1, 0}, reactant,
                                                         other, {1, 1, 1}, 0.5),
                 std::invalid_argument);
}

TEST(EndpointSymmetryTest, SessionTrainsOnTheSymmetryImageOfEachRow)
{
    gpr::neb::ActiveLearningSession session;
    session.atoms_config = threeAtomConfig();
    session.setEndpointSymmetry(bentSymmetry());
    Eigen::VectorXd x(9);
    x << 0.0, 0.05, 0.1, 0.0, 0.3, 2.0, 0.02, 0.22, 3.1;
    const auto [energy, gradient] = symmetricLeps(x);
    session.appendObservation(x, energy, gradient);
    ASSERT_EQ(session.training_obs.R.rows(), 2);
    EXPECT_EQ(session.symmetryRowsAdmitted(), 1);
    const auto symmetry = session.endpointSymmetry();
    EXPECT_TRUE(session.training_obs.R.row(1).transpose().isApprox(
        symmetry.mapPositions(x), 0.0));
    EXPECT_EQ(session.training_obs.E(1, 0), energy);
    EXPECT_TRUE(session.training_obs.G.row(1).transpose().isApprox(
        symmetry.mapGradient(gradient), 0.0));

    // A repeated draw merges into the row and its image alike, so the image
    // stays the image of the count-weighted target.
    session.appendObservation(x, energy + 0.5, gradient * 3.0);
    ASSERT_EQ(session.training_obs.R.rows(), 2);
    EXPECT_DOUBLE_EQ(session.training_obs.E(1, 0),
                     session.training_obs.E(0, 0));
    EXPECT_TRUE(session.training_obs.G.row(1).transpose().isApprox(
        symmetry.mapGradient(session.training_obs.G.row(0).transpose())));

    gpr::neb::ActiveLearningSession plain;
    plain.appendObservation(x, energy, gradient);
    EXPECT_EQ(plain.training_obs.R.rows(), 1);
}

// Rows measured before the symmetry is installed (a seeded band, an adopted
// archive) enter at their images too, once: installing it again adds nothing
// and leaves the rows' targets alone.
TEST(EndpointSymmetryTest, InstallingTheSymmetryMirrorsRowsAlreadyMeasured)
{
    gpr::neb::ActiveLearningSession session;
    session.atoms_config = threeAtomConfig();
    Eigen::VectorXd x(9);
    x << 0.0, 0.05, 0.1, 0.0, 0.3, 2.0, 0.02, 0.22, 3.1;
    const auto [energy, gradient] = symmetricLeps(x);
    session.appendObservation(x, energy, gradient);
    ASSERT_EQ(session.training_obs.R.rows(), 1);

    session.setEndpointSymmetry(bentSymmetry());
    ASSERT_EQ(session.training_obs.R.rows(), 2);
    EXPECT_EQ(session.symmetryRowsAdmitted(), 1);
    const auto& symmetry = session.endpointSymmetry();
    EXPECT_TRUE(session.training_obs.R.row(1).transpose().isApprox(
        symmetry.mapPositions(x), 0.0));
    EXPECT_EQ(session.training_obs.E(1, 0), energy);

    const gpr::Observation before = session.training_obs;
    session.setEndpointSymmetry(bentSymmetry());
    EXPECT_EQ(session.training_obs.R.rows(), 2);
    EXPECT_EQ(session.symmetryRowsAdmitted(), 1);
    EXPECT_TRUE(session.training_obs.E.isApprox(before.E, 0.0));
    EXPECT_TRUE(session.training_obs.G.isApprox(before.G, 0.0));
}

// Endpoints relaxed apart are images only to their residual. Each endpoint's
// image then lands within that residual of the other endpoint's row, and is
// refused rather than entered as a near-duplicate of it before the model has
// a resolution floor. An interior row's image is still admitted.
TEST(EndpointSymmetryTest, ImagesWithinTheEndpointResidualAreRefused)
{
    const Eigen::VectorXd reactant = bentReactant();
    Eigen::VectorXd product = mirror(reactant);
    product(3) += 2e-3;
    const auto symmetry = gpr::neb::endpointSymmetryFromPermutation(
        {2, 1, 0}, reactant, product, {1, 1, 1});
    ASSERT_GT(symmetry.resolution(), 1e-4);

    gpr::neb::ActiveLearningSession session;
    session.atoms_config = threeAtomConfig();
    for (const Eigen::VectorXd& x: {reactant, product}) {
        const auto [energy, gradient] = symmetricLeps(x);
        session.appendObservation(x, energy, gradient);
    }
    session.setEndpointSymmetry(symmetry);
    EXPECT_EQ(session.training_obs.R.rows(), 2);
    EXPECT_EQ(session.symmetryRowsAdmitted(), 0);
    EXPECT_EQ(session.symmetryRowsRejected(), 2);

    Eigen::VectorXd x(9);
    x << 0.0, 0.05, 0.1, 0.0, 0.3, 2.0, 0.02, 0.22, 3.1;
    const auto [energy, gradient] = symmetricLeps(x);
    session.appendObservation(x, energy, gradient);
    EXPECT_EQ(session.training_obs.R.rows(), 4);
    EXPECT_EQ(session.symmetryRowsAdmitted(), 1);
}

// The midpoint of the endpoints is fixed by the exchange, so its image lands
// on it to rounding. That image is refused at the model's resolution even
// with the resolution gate of measured rows turned off.
TEST(EndpointSymmetryTest, ImageOfAFixedGeometryIsRefusedAtTheModelResolution)
{
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = [](gpr::InputParameters& params,
                          gpr::AtomsConfiguration& configuration) {
        params = threeAtomParams();
        configuration = threeAtomConfig();
    };
    session.initialise();
    session.gp.setDisableOutputNormalization(true);
    session.gp.setHssvdBackend(false);
    session.setResolutionDedup(false);
    session.setEndpointSymmetry(bentSymmetry());
    const Eigen::VectorXd reactant = bentReactant();
    const auto [energy, gradient] = symmetricLeps(reactant);
    session.appendObservation(reactant, energy, gradient);
    session.refitGP(true);
    ASSERT_GT(session.observationResolutionFloor(), 0.0);
    const long admitted = session.symmetryRowsAdmitted();
    const Eigen::Index rows = session.training_obs.R.rows();

    const Eigen::VectorXd midpoint = 0.5 * (reactant + mirror(reactant));
    ASSERT_LT((session.endpointSymmetry().mapPositions(midpoint) - midpoint)
                  .cwiseAbs()
                  .maxCoeff(),
              session.observationResolutionFloor());
    const auto [mid_energy, mid_gradient] = symmetricLeps(midpoint);
    session.appendObservation(midpoint, mid_energy, mid_gradient);
    EXPECT_EQ(session.training_obs.R.rows(), rows + 1);
    EXPECT_EQ(session.symmetryRowsAdmitted(), admitted);
    EXPECT_EQ(session.symmetryRowsRejected(), 1);
}

// One measured row on one side of the exchange, farther from its mirror than
// the model's length scale. Without the symmetry the posterior at the mirror
// falls back to the prior: the constant mean happens to equal the one
// measured energy, but the force there is the prior's zero. With the
// symmetry the posterior there reproduces the data as well as it does at the
// measured row, because the training set and the inverse-distance kernel are
// both invariant under the operation.
TEST(EndpointSymmetryTest, PosteriorAtTheMirroredGeometryMatchesTheMeasuredRow)
{
    const auto symmetry = bentSymmetry();
    Eigen::VectorXd x(9);
    x << 0.0, 0.05, 0.1, 0.0, 0.3, 2.0, 0.02, 0.22, 3.1;
    const Eigen::VectorXd image = symmetry.mapPositions(x);
    const auto [energy, gradient] = symmetricLeps(x);
    const Eigen::VectorXd image_gradient = symmetry.mapGradient(gradient);

    struct Prediction {
        double energy_error[2];
        double gradient_error[2];
        Eigen::VectorXd gradient[2];
        double noise;
    };
    const auto predict = [&](bool with_symmetry) {
        gpr::neb::ActiveLearningSession session;
        session.gp_setup = [](gpr::InputParameters& params,
                              gpr::AtomsConfiguration& configuration) {
            params = threeAtomParams();
            configuration = threeAtomConfig();
        };
        session.initialise();
        session.gp.setDisableOutputNormalization(true);
        session.gp.setHssvdBackend(false);
        if (with_symmetry) session.setEndpointSymmetry(symmetry);
        session.appendObservation(x, energy, gradient);
        session.refitGP(true);
        gpr::Observation at;
        at.R.resize(2, 9);
        at.R.row(0) = x.transpose();
        at.R.row(1) = image.transpose();
        at.E.resize(1, 2);
        at.G.resize(2, 9);
        session.gp.calculatePotentialDispatched(at);
        Prediction out;
        const Eigen::VectorXd truth[2] = {gradient, image_gradient};
        for (int i = 0; i < 2; ++i) {
            out.gradient[i] = at.G.row(i).transpose();
            out.energy_error[i] = std::abs(at.E(0, i) - energy);
            out.gradient_error[i] =
                (out.gradient[i] - truth[i]).cwiseAbs().maxCoeff();
        }
        out.noise = std::sqrt(session.gp.getSigma2());
        return out;
    };

    const Prediction plain = predict(false);
    EXPECT_GT(plain.gradient_error[1],
              0.5 * image_gradient.cwiseAbs().maxCoeff());
    EXPECT_GT(plain.gradient_error[1], plain.gradient_error[0] + plain.noise);

    const Prediction augmented = predict(true);
    EXPECT_LE(std::abs(augmented.energy_error[1] - augmented.energy_error[0]),
              augmented.noise);
    EXPECT_LE(augmented.gradient_error[1],
              augmented.gradient_error[0] + augmented.noise);
    EXPECT_LE(
        (augmented.gradient[1] - symmetry.mapGradient(augmented.gradient[0]))
            .cwiseAbs()
            .maxCoeff(),
        augmented.noise);
}

TEST(EndpointSymmetryTest, GpNebRefusesASymmetryItCannotUse)
{
    gpr::neb::GPNEBConfig config;
    config.mode = gpr::neb::NEBMode::GP_OIE;
    config.n_atoms = 3;
    config.atomic_numbers = {1, 1, 1};
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = threeAtomParams();
        atoms = threeAtomConfig();
    };
    config.symmetry_permutation = {2, 1, 0};
    config.use_idpp = false;
    config.verbose = false;
    config.max_outer_iter = 1;
    const auto oracle = [](const Eigen::VectorXd& x) {
        return symmetricLeps(x);
    };
    const Eigen::VectorXd reactant = bentReactant();
    EXPECT_THROW(
        (void)gpr::neb::gpNEB(oracle, reactant, mirror(reactant), 5, config),
        std::invalid_argument);

    gpr::neb::ActiveLearningSession session;
    Eigen::VectorXd product = mirror(reactant);
    product(2) += 2.0;
    product(5) += 2.0;
    EXPECT_THROW(
        (void)gpr::neb::gpNEB(oracle, reactant, product, 5, config, &session),
        std::invalid_argument);
}

TEST(EndpointSymmetryTest, GpNebMirrorsEveryOracleRowOfADegenerateExchange)
{
    gpr::neb::GPNEBConfig config;
    config.mode = gpr::neb::NEBMode::GP_OIE;
    config.n_atoms = 3;
    config.atomic_numbers = {1, 1, 1};
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = threeAtomParams();
        params.max_iter.value = 50;
        atoms = threeAtomConfig();
    };
    config.symmetry_permutation = {2, 1, 0};
    config.use_idpp = false;
    config.use_adaptive_prune = false;
    config.verbose = false;
    config.max_outer_iter = 6;
    const auto oracle = [](const Eigen::VectorXd& x) {
        return symmetricLeps(x);
    };
    const Eigen::VectorXd reactant = bentReactant();
    gpr::neb::ActiveLearningSession session;
    const auto result = gpr::neb::gpNEB(oracle, reactant, mirror(reactant), 7,
                                        config, &session);
    EXPECT_GT(result.oracle_calls, 2);
    EXPECT_GT(session.symmetryRowsAdmitted(), 0);
    const auto& symmetry = session.endpointSymmetry();
    const auto& rows = session.training_obs;
    const double floor = session.observationResolutionFloor();
    for (Eigen::Index r = 0; r < rows.R.rows(); ++r) {
        const Eigen::VectorXd image =
            symmetry.mapPositions(rows.R.row(r).transpose());
        EXPECT_TRUE(session.nearestTrainingDistance(image) <=
                    std::max(floor, 0.0))
            << "row " << r;
    }
}
