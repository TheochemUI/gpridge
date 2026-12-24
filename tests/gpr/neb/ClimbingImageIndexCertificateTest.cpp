// Index-1 certificate for a climbing image: a three-atom analytic oracle on
// internal coordinates (two bonds, one angle) with a chosen curvature sign
// per coordinate, so the stationary point at q0 has a known Hessian index.
#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

#include "../../../gpr/auxiliary/AdditionalFunctionality.h"
#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/neb/OCINEBController.h"
#include "../../../gpr/neb/SaddlePolish.h"
#include "../../../gpr/neb/Session.h"
#include "../../../gpr/optimization/PhysicalCurvatureBasis.h"
#include "../../../structures/Structures.h"

namespace {

TEST(PhysicalCurvatureBasis, PreservesMassOrthogonalityAndLinearModes)
{
    gpr::Coord positions(1, 9);
    positions << 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 3.0, 0.0;
    gpr::AtomsConfiguration config;
    config.atomic_masses.resize(3);
    config.atomic_masses << 1.0, 12.0, 16.0;
    for (bool linear: {false, true}) {
        if (linear) positions.row(0).tail<3>() << 7.0, 0.0, 0.0;
        const Eigen::MatrixXd basis =
            gpr::optim::physicalCurvatureBasis(positions, config);
        ASSERT_EQ(basis.cols(), linear ? 4 : 3);
        EXPECT_LT((basis.transpose() * basis -
                   Eigen::MatrixXd::Identity(basis.cols(), basis.cols()))
                      .norm(),
                  1e-13);
        Eigen::MatrixXd rigid = dimer::rigid_motion_basis(positions);
        for (Eigen::Index atom = 0; atom < 3; ++atom)
            rigid.middleRows(3 * atom, 3) *= config.atomic_masses(atom);
        EXPECT_LT((rigid.transpose() * basis).norm(), 1e-13);
    }
}

TEST(PhysicalCurvatureBasis, KeepsPeriodicRotationsAndAnchoredCoordinates)
{
    gpr::Coord positions(1, 9);
    positions << 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 3.0, 0.0;
    gpr::AtomsConfiguration config;
    config.atomic_masses.resize(3);
    config.atomic_masses << 1.0, 12.0, 16.0;
    config.cell[0] = config.cell[4] = config.cell[8] = 10.0;
    const auto periodic = gpr::optim::physicalCurvatureBasis(positions, config);
    ASSERT_EQ(periodic.cols(), 6);
    config.is_frozen.resize(1, 3);
    config.is_frozen << MOVING_ATOM, MOVING_ATOM, FROZEN_ATOM;
    const auto anchored = gpr::optim::physicalCurvatureBasis(positions, config);
    EXPECT_EQ(anchored, Eigen::MatrixXd::Identity(9, 9));
}

TEST(SaddlePolishTest, UsesTheConfiguredPhysicalStepSpace)
{
    Eigen::VectorXd positions(9);
    positions << 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 3.0, 0.0;
    gpr::AtomsConfiguration config;
    config.is_frozen.resize(1, 3);
    config.is_frozen.setConstant(MOVING_ATOM);

    const Eigen::MatrixXd molecule =
        gpr::neb::detail::saddlePolishBasis(positions, config);
    ASSERT_EQ(molecule.cols(), 3);
    const gpr::Coord geometry = positions.transpose();
    const Eigen::MatrixXd rigid = dimer::rigid_motion_basis(geometry);
    EXPECT_LT((rigid.transpose() * molecule).norm(), 1e-13);
    Eigen::VectorXd translation_force = Eigen::VectorXd::Zero(9);
    for (Eigen::Index atom = 0; atom < 3; ++atom)
        translation_force(3 * atom) = 1.0;
    EXPECT_LT(gpr::neb::detail::saddlePolishForceMagnitude(
                  positions, translation_force, config),
              1e-13);

    config.cell[0] = config.cell[4] = config.cell[8] = 10.0;
    const Eigen::MatrixXd periodic =
        gpr::neb::detail::saddlePolishBasis(positions, config);
    ASSERT_EQ(periodic.cols(), 6);
    const Eigen::MatrixXd translations =
        dimer::rigid_motion_basis(geometry, false);
    EXPECT_LT((translations.transpose() * periodic).norm(), 1e-13);
    const Eigen::MatrixXd rotations =
        dimer::rigid_motion_basis(geometry).rightCols(3);
    EXPECT_GT((rotations.transpose() * periodic).norm(), 0.1);
    Eigen::VectorXd rotation_force = Eigen::VectorXd::Zero(9);
    for (Eigen::Index atom = 0; atom < 3; ++atom)
        rotation_force.segment<3>(3 * atom) =
            Eigen::Vector3d::UnitZ().cross(positions.segment<3>(3 * atom));
    EXPECT_GT(gpr::neb::detail::saddlePolishForceMagnitude(
                  positions, rotation_force, config),
              0.1);

    config.cell[0] = config.cell[4] = config.cell[8] = 0.0;
    config.is_frozen << MOVING_ATOM, FROZEN_ATOM, MOVING_ATOM;
    const Eigen::MatrixXd anchored =
        gpr::neb::detail::saddlePolishBasis(positions, config);
    ASSERT_EQ(anchored.cols(), 6);
    EXPECT_EQ(anchored.middleRows(3, 3).norm(), 0.0);
    Eigen::VectorXd fixed_force = Eigen::VectorXd::Zero(9);
    fixed_force.segment<3>(3).setConstant(2.0);
    EXPECT_DOUBLE_EQ(gpr::neb::detail::saddlePolishForceMagnitude(
                         positions, fixed_force, config),
                     0.0);
    EXPECT_LT(
        (anchored.transpose() * anchored - Eigen::MatrixXd::Identity(6, 6))
            .norm(),
        1e-14);

    config.is_frozen.setConstant(FROZEN_ATOM);
    const Eigen::MatrixXd immobile =
        gpr::neb::detail::saddlePolishBasis(positions, config);
    EXPECT_EQ(immobile.rows(), positions.size());
    EXPECT_EQ(immobile.cols(), 0);
}

TEST(PhysicalCurvatureBasis, RejectsInvalidInputMasses)
{
    gpr::Coord positions(1, 9);
    positions << 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 3.0, 0.0;
    gpr::AtomsConfiguration config;
    config.atomic_masses = Eigen::VectorXd::Ones(2);
    EXPECT_THROW(gpr::optim::physicalCurvatureBasis(positions, config),
                 std::invalid_argument);
    config.atomic_masses = Eigen::VectorXd::Ones(3);
    for (double bad: {0.0, -1.0, std::numeric_limits<double>::quiet_NaN()}) {
        config.atomic_masses(1) = bad;
        EXPECT_THROW(gpr::optim::physicalCurvatureBasis(positions, config),
                     std::invalid_argument);
    }
}

TEST(SaddlePolishTest, ForceAcceptanceUsesTheAtomicVectorNorm)
{
    const Eigen::VectorXd positions = Eigen::VectorXd::Zero(9);
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(9);
    gradient.head<3>() << 0.04, 0.04, 0.0;
    gpr::neb::ActiveLearningSession session;
    int calls = 0;
    const gpr::neb::NEBOracle oracle = [&](const Eigen::VectorXd& point) {
        ++calls;
        return std::make_pair(0.0, Eigen::VectorXd::Zero(point.size()).eval());
    };
    const auto diagonal = gpr::neb::polishSaddleOnSurrogate(
        oracle, session, positions, 0.0, gradient, 0.05, 0, 0.05, 1e-3);
    gradient.head<3>() << std::sqrt(0.0032), 0.0, 0.0;
    const auto axial = gpr::neb::polishSaddleOnSurrogate(
        oracle, session, positions, 0.0, gradient, 0.05, 0, 0.05, 1e-3);
    EXPECT_FALSE(diagonal.converged);
    EXPECT_FALSE(axial.converged);
    EXPECT_EQ(diagonal.converged, axial.converged);
    EXPECT_NEAR(diagonal.final_max_atom_force, std::sqrt(0.0032), 1e-14);
    EXPECT_NEAR(diagonal.final_max_atom_force, axial.final_max_atom_force,
                1e-14);
    EXPECT_EQ(calls, 0);
}

gpr::InputParameters makeParams()
{
    gpr::InputParameters params;
    params.gp_sigma2.value = 1e-6;
    params.jitter_sigma2.value = 1e-6;
    params.sigma2.value = 1e-8;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.prior_mu.value = 0;
    params.prior_nu.value = 20;
    params.prior_s2.value = 1;
    params.optimization_alg.value = "SCG_opt";
    params.max_iter.value = 20;
    params.tolerance_func.value = 1e-4;
    params.tolerance_sol.value = 1e-4;
    params.lambda_limit.value = 1e16;
    params.lambda.value = 100.0;
    params.check_derivative.value = "false";
    params.es_dist_metric.value = DistanceMetricType::EMD;
    params.fps_metric.value = DistanceMetricType::EMD;
    params.fps_history.value = 5;
    return params;
}

gpr::AtomsConfiguration makeConfig(const Eigen::VectorXd& x0)
{
    gpr::AtomsConfiguration cfg;
    const gpr::Index_t n_atoms = x0.size() / 3;
    cfg.positions.resize(1, 3 * n_atoms);
    for (gpr::Index_t i = 0; i < 3 * n_atoms; ++i)
        cfg.positions(0, i) = x0(i);
    cfg.is_frozen.resize(1, n_atoms);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, n_atoms);
    for (gpr::Index_t i = 0; i < n_atoms; ++i)
        cfg.id(0, i) = i;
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

// H = diag(2, 4, -1), g = (2, 2, 1). An unset session configuration leaves
// every coordinate free, so 1/2 g^T H^{-1} g = 1/2 (4/2 + 4/4 + 1/(-1)) = 1.
// A zero kernel makes that Hessian the surrogate mean. The trial force does
// not fall, and the report keeps this correction at the query.
TEST(SaddlePolishTest, QuadraticCorrectionMatchesHalfInverseForm)
{
    const Eigen::VectorXd positions = Eigen::VectorXd::Zero(3);
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(3, 3);
    hessian.diagonal() << 2.0, 4.0, -1.0;
    Eigen::VectorXd gradient(3);
    gradient << 2.0, 2.0, 1.0;
    const auto energy_of = [&](const Eigen::VectorXd& x) {
        const Eigen::VectorXd displacement = x - positions;
        return gradient.dot(displacement) +
               0.5 * displacement.dot(hessian * displacement);
    };
    const auto gradient_of = [&](const Eigen::VectorXd& x) {
        return Eigen::VectorXd(gradient + hessian * (x - positions));
    };

    gpr::neb::ActiveLearningSession session;
    session.gp_setup = [&](gpr::InputParameters& params,
                           gpr::AtomsConfiguration& cfg) {
        params = makeParams();
        params.max_iter.value = 0;
        params.report_level.value = 0;
        params.jitter_sigma2.value = 1e-8;
        cfg = makeConfig(positions);
    };
    session.initialise();
    session.atoms_config = gpr::AtomsConfiguration{};
    auto& gp = session.gp;
    gp.setDisableOutputNormalization(true);
    gp.setHssvdBackend(false);
    gp.getSexpAtCovarianceFunction().setMagnSigma2(0.0);
    gp.getSexpAtCovarianceFunction().setLengthScale(1.0);
    gp.getConstantCovarianceFunction().setConstSigma2(0.0);
    gp.setJitterSigma2(1e-8);
    gp.setScgMaxIterationsForTesting(0);
    gp.setSecantQuadraticPrior(positions, gradient, hessian, 0.0);

    gpr::Observation training;
    training.R.resize(2, 3);
    training.E.resize(2, 1);
    training.G.resize(2, 3);
    training.R.row(0) = positions.transpose();
    training.R.row(1) << 0.2, -0.1, 0.05;
    for (Eigen::Index row = 0; row < training.R.rows(); ++row) {
        const Eigen::VectorXd x = training.R.row(row).transpose();
        training.E(row, 0) = energy_of(x);
        training.G.row(row) = gradient_of(x).transpose();
    }
    gp.updateModelWithFullData(training);

    const Eigen::MatrixXd basis =
        gpr::neb::detail::saddlePolishBasis(positions, session.atoms_config);
    EXPECT_TRUE(basis.isApprox(Eigen::MatrixXd::Identity(3, 3)));
    Eigen::MatrixXd mean_hessian;
    ASSERT_TRUE(gp.calculateMeanHessian(positions.transpose(), mean_hessian));
    EXPECT_NEAR((mean_hessian - hessian).norm(), 0.0, 1e-12);

    const gpr::neb::NEBOracle oracle = [](const Eigen::VectorXd& point) {
        Eigen::VectorXd force = Eigen::VectorXd::Zero(point.size());
        force(0) = 10.0;
        return std::make_pair(0.0, force);
    };
    const auto result = gpr::neb::polishSaddleOnSurrogate(
        oracle, session, positions, 0.0, gradient, 0.05, 1, 0.0, 1e-3);
    EXPECT_EQ(result.steps, 0);
    EXPECT_LT((result.positions - positions).norm(), 1e-12);
    EXPECT_NEAR(result.quadratic_correction, 1.0, 1e-12);
}

// E = 1/2 sum_i k_i (q_i - q0_i)^2 on (r01, r12, theta); G = J^T k (q - q0).
struct InternalOracle {
    std::shared_ptr<gpr::geometry::InternalCoordinateSet> set;
    Eigen::Vector3d k;
    Eigen::Vector3d q0;
    std::pair<double, Eigen::VectorXd> operator()(
        const Eigen::VectorXd& x) const
    {
        const Eigen::VectorXd q = set->values(x);
        const Eigen::MatrixXd J = set->jacobian(x);
        const Eigen::Vector3d d = q - q0;
        const double e = 0.5 * (k.array() * d.array() * d.array()).sum();
        const Eigen::VectorXd g =
            J.transpose() * (k.array() * d.array()).matrix();
        return {e, g};
    }
};

Eigen::VectorXd anchor()
{
    Eigen::VectorXd x(9);
    x << -1.0, 0.15, 0.0, 0.0, 0.0, 0.0, 1.05, 0.2, 0.0;
    return x;
}

gpr::neb::ClimbingImageIndexCertificate runCertificate(
    const Eigen::Vector3d& k, bool radial_only = false,
    double oracle_step = 1e-3)
{
    using gpr::geometry::PrimitiveInternal;
    auto set = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        3, std::vector<char>{},
        std::vector<PrimitiveInternal>{PrimitiveInternal::bond(0, 1),
                                       PrimitiveInternal::bond(1, 2),
                                       PrimitiveInternal::angle(0, 1, 2)});
    const Eigen::VectorXd x0 = anchor();
    InternalOracle oracle{set, k, set->values(x0)};
    gpr::neb::NEBOracle neb_oracle = [&](const Eigen::VectorXd& x) {
        return oracle(x);
    };
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = [x0](gpr::InputParameters& params,
                            gpr::AtomsConfiguration& cfg) {
        params = makeParams();
        cfg = makeConfig(x0);
    };
    session.initialise();
    // Train around the stationary point: the surrogate Hessian is what the
    // certificate diagonalises.
    std::mt19937 rng(7);
    std::normal_distribution<double> noise(0.0, 0.08);
    for (int s = 0; s < 14; ++s) {
        Eigen::VectorXd x = x0;
        if (s > 0 && !radial_only) {
            for (Eigen::Index i = 0; i < x.size(); ++i)
                x(i) += noise(rng);
        } else if (s > 0) {
            // Stretch the two bonds only: the angle is never sampled, so the
            // surrogate cannot know its curvature and orders the modes wrong.
            const Eigen::Vector3d b = x0.segment<3>(3);
            const Eigen::Vector3d ua = (x0.segment<3>(0) - b).normalized();
            const Eigen::Vector3d uc = (x0.segment<3>(6) - b).normalized();
            x.segment<3>(0) += noise(rng) * ua;
            x.segment<3>(6) += noise(rng) * uc;
        }
        const auto [e, g] = oracle(x);
        session.appendObservation(x, e, g);
    }
    // First fit as the band does it: seeds re-initialised, optimizer run.
    session.refitGP(/*reinit_seeds=*/true);
    // An independent fourth-order gradient stencil checks the surrogate at
    // its center, irrespective of the true-surface probe spacing.
    constexpr double mean_step = 1e-4;
    gpr::Observation mean_probes;
    mean_probes.R.resize(4 * x0.size(), x0.size());
    for (Eigen::Index j = 0; j < x0.size(); ++j) {
        for (int offset = 0; offset < 4; ++offset) {
            const double shifts[] = {-2.0, -1.0, 1.0, 2.0};
            mean_probes.R.row(4 * j + offset) = x0.transpose();
            mean_probes.R(4 * j + offset, j) += shifts[offset] * mean_step;
        }
    }
    session.gp.calculatePotentialDispatched(mean_probes);
    Eigen::MatrixXd mean_hessian(x0.size(), x0.size());
    for (Eigen::Index j = 0; j < x0.size(); ++j)
        mean_hessian.col(j) =
            (mean_probes.G.row(4 * j) - 8.0 * mean_probes.G.row(4 * j + 1) +
             8.0 * mean_probes.G.row(4 * j + 2) - mean_probes.G.row(4 * j + 3))
                .transpose() /
            (12.0 * mean_step);
    const Eigen::MatrixXd physical = gpr::optim::physicalCurvatureBasis(
        x0.transpose(), session.atoms_config);
    const Eigen::MatrixXd reduced =
        physical.transpose() *
        (0.5 * (mean_hessian + mean_hessian.transpose())) * physical;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> reference(reduced);
    const auto [e0, g0] = oracle(x0);
    const auto certificate = gpr::neb::certifyClimbingImageIndex(
        neb_oracle, session, x0, e0, g0, oracle_step, /*max_move=*/0.1,
        /*force_tol=*/0.05);
    if (certificate.evaluated) {
        EXPECT_EQ(reference.info(), Eigen::Success);
        const double tolerance =
            2e-6 * std::max(1.0, reference.eigenvalues().cwiseAbs().maxCoeff());
        EXPECT_NEAR(certificate.surrogate_lambda1, reference.eigenvalues()(0),
                    tolerance);
        EXPECT_NEAR(certificate.surrogate_lambda2, reference.eigenvalues()(1),
                    tolerance);
    }
    return certificate;
}

}  // namespace

TEST(ClimbingImageIndexCertificate, SurrogateCurvatureUsesTheMeanAtTheCenter)
{
    const auto certificate =
        runCertificate(Eigen::Vector3d(-2.0, 3.0, 4.0), false, 0.03);
    ASSERT_TRUE(certificate.evaluated);
}

TEST(ClimbingImageIndexCertificate, NonRigidNegativeModeSurvivesBasisCompletion)
{
    Eigen::VectorXd x0(24);
    x0 << 1.2227492505241075, -0.39313243229717276, -0.051673609867152234,
        0.3749907142611648, 0.7151625394248312, -0.01759273205816087,
        -0.013005447082416577, -0.8687383441761732, 0.09533187591511101,
        1.6073816528240987, -0.7262908372397456, -1.0059976442239207,
        1.7957903474694745, -0.6403605685873973, 0.8315982540089536,
        0.20232478477886381, 1.2621592031771947, 0.8975718946425439,
        0.0277603459091502, 1.185651096981715, -0.9255236266026678,
        -1.1910601576715363, -0.3464311354488053, 0.1828091936876909;
    const Eigen::Vector3d bond =
        (x0.segment<3>(21) - x0.segment<3>(18)).normalized();
    Eigen::VectorXd mode = Eigen::VectorXd::Zero(x0.size());
    mode.segment<3>(18) = -bond / std::sqrt(2.0);
    mode.segment<3>(21) = bond / std::sqrt(2.0);
    // Relative bond motion is orthogonal to translations and rotations.
    // H = I - 2 v v^T has curvature -1 along v and +1 on its complement.
    gpr::neb::NEBOracle oracle = [x0, mode](const Eigen::VectorXd& x) {
        const Eigen::VectorXd displacement = x - x0;
        const double along_mode = mode.dot(displacement);
        return std::make_pair(
            0.5 * displacement.squaredNorm() - along_mode * along_mode,
            Eigen::VectorXd(displacement - 2.0 * along_mode * mode));
    };
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = [x0](gpr::InputParameters& params,
                            gpr::AtomsConfiguration& config) {
        params = makeParams();
        config = makeConfig(x0);
    };
    session.initialise();
    for (double step: {-0.05, 0.0, 0.05}) {
        const Eigen::VectorXd x = x0 + step * mode;
        const auto [energy, gradient] = oracle(x);
        session.appendObservation(x, energy, gradient);
    }
    session.refitGP(/*reinit_seeds=*/true);
    const auto certificate = gpr::neb::certifyClimbingImageIndex(
        oracle, session, x0, 0.0, Eigen::VectorXd::Zero(x0.size()),
        /*hessian_fd_step=*/1e-3, /*max_move=*/0.0, /*force_tol=*/0.05);

    ASSERT_TRUE(certificate.verified) << certificate.reason;
    EXPECT_EQ(certificate.oracle_calls, 36);
    EXPECT_NEAR(certificate.oracle_curvature1, -1.0, 1e-10);
    EXPECT_NEAR(certificate.oracle_curvature2, 1.0, 1e-10);
    EXPECT_NEAR(std::abs(certificate.mode1.dot(mode)), 1.0, 1e-10);
    EXPECT_TRUE(certificate.certified);
}

TEST(ClimbingImageIndexCertificate, RefinedNegativePairEscapesNoisyFullStencil)
{
    using gpr::geometry::PrimitiveInternal;
    const Eigen::VectorXd x0 = anchor();
    const gpr::geometry::InternalCoordinateSet bonds(
        3, std::vector<char>{},
        {PrimitiveInternal::bond(0, 1), PrimitiveInternal::bond(1, 2),
         PrimitiveInternal::bond(0, 2)});
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(
        bonds.jacobian(x0).transpose());
    const Eigen::MatrixXd basis =
        qr.householderQ() * Eigen::MatrixXd::Identity(9, 3);
    const Eigen::Vector3d spectrum(-2.0, 1.0, -0.01);
    constexpr double separation = 0.01;
    constexpr double cross = 0.05 / (separation * separation);
    const auto energy_gradient = [&](const Eigen::VectorXd& x) {
        const Eigen::Vector3d q = basis.transpose() * (x - x0);
        Eigen::Vector3d g = spectrum.cwiseProduct(q);
        g(1) += 3.0 * cross * q(1) * q(1) * q(2);
        g(2) += cross * q(1) * q(1) * q(1);
        return std::make_pair(0.5 * q.dot(spectrum.cwiseProduct(q)) +
                                  cross * q(1) * q(1) * q(1) * q(2),
                              Eigen::VectorXd(basis * g));
    };
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = [x0](gpr::InputParameters& params,
                            gpr::AtomsConfiguration& cfg) {
        params = makeParams();
        cfg = makeConfig(x0);
    };
    session.initialise();
    for (double offset: {-0.02, 0.0, 0.02})
        for (int mode = 0; mode < 3; ++mode) {
            const Eigen::VectorXd x = x0 + offset * basis.col(mode);
            const auto [e, g] = energy_gradient(x);
            session.appendObservation(x, e, g);
        }
    session.refitGP(true);
    const auto rows = session.training_obs.R.rows();
    int measured = 0;
    const gpr::neb::NEBOracle oracle = [&](const Eigen::VectorXd& x) {
        ++measured;
        return energy_gradient(x);
    };
    const auto certificate = gpr::neb::certifyClimbingImageIndex(
        oracle, session, x0, 0.0, Eigen::VectorXd::Zero(9), separation, 0.05,
        0.05);
    ASSERT_TRUE(certificate.verified);
    EXPECT_FALSE(certificate.certified);
    EXPECT_EQ(certificate.oracle_calls, measured);
    EXPECT_EQ(session.training_obs.R.rows(), rows + measured);
    ASSERT_EQ(certificate.displaced_positions.size(), x0.size())
        << certificate.reason;
    const Eigen::Vector3d escape =
        basis.transpose() * (certificate.displaced_positions - x0);
    EXPECT_LT(escape.dot(spectrum.cwiseProduct(escape)), 0.0);
    EXPECT_LT(certificate.oracle_curvature2,
              -certificate.residual2 / separation);
}

TEST(ClimbingImageIndexCertificate,
     RefinedPositiveComplementResolvesAnisotropicError)
{
    using gpr::geometry::PrimitiveInternal;
    const Eigen::VectorXd x0 = anchor();
    const gpr::geometry::InternalCoordinateSet bonds(
        3, std::vector<char>{},
        {PrimitiveInternal::bond(0, 1), PrimitiveInternal::bond(1, 2),
         PrimitiveInternal::bond(0, 2)});
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(
        bonds.jacobian(x0).transpose());
    const Eigen::MatrixXd basis =
        qr.householderQ() * Eigen::MatrixXd::Identity(9, 3);
    const Eigen::Vector3d spectrum(-2.0, 1.0, 0.01);
    constexpr double separation = 0.01;
    constexpr double cross = 0.05 / (separation * separation);
    const auto energy_gradient = [&](const Eigen::VectorXd& x) {
        const Eigen::Vector3d q = basis.transpose() * (x - x0);
        Eigen::Vector3d g = spectrum.cwiseProduct(q);
        g(1) += 3.0 * cross * q(1) * q(1) * q(2);
        g(2) += cross * q(1) * q(1) * q(1);
        return std::make_pair(0.5 * q.dot(spectrum.cwiseProduct(q)) +
                                  cross * q(1) * q(1) * q(1) * q(2),
                              Eigen::VectorXd(basis * g));
    };
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = [x0](gpr::InputParameters& params,
                            gpr::AtomsConfiguration& cfg) {
        params = makeParams();
        cfg = makeConfig(x0);
    };
    session.initialise();
    for (double offset: {-0.02, 0.0, 0.02})
        for (int mode = 0; mode < 3; ++mode) {
            const Eigen::VectorXd x = x0 + offset * basis.col(mode);
            const auto [e, g] = energy_gradient(x);
            session.appendObservation(x, e, g);
        }
    session.refitGP(true);
    const int prior_measurements =
        std::accumulate(session.training_multiplicity.begin(),
                        session.training_multiplicity.end(), 0);
    int measured = 0;
    const gpr::neb::NEBOracle oracle = [&](const Eigen::VectorXd& x) {
        ++measured;
        return energy_gradient(x);
    };
    const auto certificate = gpr::neb::certifyClimbingImageIndex(
        oracle, session, x0, 0.0, Eigen::VectorXd::Zero(9), separation, 0.05,
        0.05);
    ASSERT_TRUE(certificate.verified);
    EXPECT_TRUE(certificate.certified) << certificate.reason;
    EXPECT_EQ(certificate.displaced_positions.size(), 0);
    // The complete coarse stencil is six calls; the asymmetry of the
    // doubly measured coupling is its own error and resolves the soft
    // positive curvature without a refinement.
    EXPECT_GE(measured, 6);
    EXPECT_EQ(certificate.oracle_calls, measured);
    EXPECT_EQ(std::accumulate(session.training_multiplicity.begin(),
                              session.training_multiplicity.end(), 0),
              prior_measurements + measured);
}

TEST(ClimbingImageIndexCertificate, FiniteForceIndexUsesTheInputMassMetric)
{
    Eigen::VectorXd center(9);
    center << 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 3.0, 0.0;
    const Eigen::Vector3d stiffness(-1.0, 0.001, 1.0);
    const Eigen::Vector3d lengths(3.995, 3.02, 5.005);
    const std::array<std::pair<int, int>, 3> pairs{{{0, 1}, {0, 2}, {1, 2}}};
    const gpr::neb::NEBOracle oracle = [&](const Eigen::VectorXd& x) {
        double energy = 0.0;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(9);
        for (int pair = 0; pair < 3; ++pair) {
            const auto [left, right] = pairs[pair];
            const Eigen::Vector3d delta =
                x.segment<3>(3 * left) - x.segment<3>(3 * right);
            const double distance = delta.norm();
            const double extension = distance - lengths(pair);
            energy += 0.5 * stiffness(pair) * extension * extension;
            const Eigen::Vector3d force =
                stiffness(pair) * extension * delta / distance;
            gradient.segment<3>(3 * left) += force;
            gradient.segment<3>(3 * right) -= force;
        }
        return std::make_pair(energy, gradient);
    };
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = [center](gpr::InputParameters& params,
                                gpr::AtomsConfiguration& cfg) {
        params = makeParams();
        cfg = makeConfig(center);
        cfg.atomic_masses = Eigen::Vector3d(1.0, 12.0, 16.0);
    };
    session.initialise();
    for (Eigen::Index coordinate = 0; coordinate < 9; ++coordinate)
        for (double step: {-0.01, 0.01}) {
            Eigen::VectorXd position = center;
            position(coordinate) += step;
            const auto [energy, gradient] = oracle(position);
            session.appendObservation(position, energy, gradient);
        }
    session.refitGP(true);
    const auto [energy, gradient] = oracle(center);
    ASSERT_LT(gradient.norm(), 0.05);
    const auto certificate = gpr::neb::certifyClimbingImageIndex(
        oracle, session, center, energy, gradient, 1e-3, 0.05, 0.05);
    ASSERT_TRUE(certificate.verified) << certificate.reason;
    // The second curvature in the mass metric is the small negative
    // geometric term of the strained pairs, resolved by the stencil: the
    // Hessian at this point has index two, as the validation stencil
    // would report. The point is not stationary, and the stationary
    // curvature's posterior leaves the sign there undetermined, so the
    // certificate asks for a force polish below the tolerance instead of
    // an escape along the mode.
    EXPECT_FALSE(certificate.certified) << certificate.reason;
    EXPECT_LT(certificate.oracle_curvature2, 0.0);
    EXPECT_EQ(certificate.displaced_positions.size(), 0) << certificate.reason;
    EXPECT_GT(certificate.polish_force_target, 0.0) << certificate.reason;
    EXPECT_LT(certificate.polish_force_target, 0.05) << certificate.reason;
}

namespace {
void checkBandRidgeIndexMeasurement(bool dimer_ran)
{
    using namespace gpr::neb;
    using gpr::geometry::PrimitiveInternal;
    auto set = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        3, std::vector<char>{},
        std::vector<PrimitiveInternal>{PrimitiveInternal::bond(0, 1),
                                       PrimitiveInternal::bond(1, 2),
                                       PrimitiveInternal::angle(0, 1, 2)});
    const Eigen::VectorXd x0 = anchor();
    const Eigen::Vector3d q0 = set->values(x0);
    NEBOracle oracle = [set, q0](const Eigen::VectorXd& x) {
        const Eigen::Vector3d d = set->values(x) - q0;
        const double t = d(0) / 0.4;
        const double t2 = t * t;
        const double e = -t2 + 12.0 * t2 * t2 - 16.0 * t2 * t2 * t2 +
                         d(1) * d(1) + d(2) * d(2);
        Eigen::Vector3d gq;
        gq << (-2.0 * t + 48.0 * t * t2 - 96.0 * t * t2 * t2) / 0.4, 2.0 * d(1),
            2.0 * d(2);
        return std::make_pair(
            e, Eigen::VectorXd(set->jacobian(x).transpose() * gq));
    };
    const Eigen::Vector3d u =
        (x0.segment<3>(0) - x0.segment<3>(3)).normalized();
    auto along_bond = [&](double t) {
        Eigen::VectorXd x = x0;
        x.segment<3>(0) += 0.4 * t * u;
        return x;
    };
    ActiveLearningSession session;
    session.gp_setup = [x0](gpr::InputParameters& params,
                            gpr::AtomsConfiguration& cfg) {
        params = makeParams();
        cfg = makeConfig(x0);
    };
    session.initialise();
    std::mt19937 rng(7);
    std::normal_distribution<double> noise(0.0, 0.02);
    for (int i = 0; i < 14; ++i) {
        Eigen::VectorXd x = x0;
        for (Eigen::Index j = 0; j < x.size(); ++j)
            x(j) += noise(rng);
        const auto [e, g] = oracle(x);
        session.appendObservation(x, e, g);
    }
    for (double t: {-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0}) {
        const Eigen::VectorXd x = along_bond(t);
        const auto [e, g] = oracle(x);
        session.appendObservation(x, e, g);
    }
    session.refitGP(/*reinit_seeds=*/true);

    gpr::EigenMatrix rows(3, 9);
    rows.row(0) = along_bond(-1.0).transpose();
    rows.row(1) = x0.transpose();
    rows.row(2) = along_bond(1.0).transpose();
    OCINEBResult result;
    result.neb_result.path = std::make_unique<NEBPath>(rows, 1.0);
    result.neb_result.converged = true;
    result.neb_result.stop_reason = GPNEBStopReason::Converged;
    result.neb_result.max_energy_image = 1;
    result.dimer_ran = dimer_ran;
    result.dimer_converged = dimer_ran;
    for (int i = 0; i < 3; ++i) {
        auto& image = result.neb_result.path->image(i);
        const auto [e, g] = oracle(image.positions);
        image.energy = e;
        image.gradient = g;
        image.evaluated = true;
    }
    GPNEBConfig config;
    config.n_atoms = 3;
    config.gp_setup = session.gp_setup;
    config.conv_tol = 0.05;
    config.band_certificate_force_scale = 0.0;
    config.ci_index_certificate = true;
    config.band_midpoint_certificate = true;
    int measured_calls = 0;
    NEBOracle counted_oracle = [&](const Eigen::VectorXd& x) {
        ++measured_calls;
        return oracle(x);
    };
    certifyOCINEBResult(result, counted_oracle, along_bond(-1.0),
                        along_bond(1.0), 1, config, OCINEBConfig{}, session);

    ASSERT_TRUE(result.band_midpoint_evaluated);
    EXPECT_FALSE(result.band_midpoint_holds);
    EXPECT_GT(result.band_midpoint_excess, 0.0);
    EXPECT_TRUE(result.ci_index_evaluated);
    EXPECT_TRUE(result.ci_index_verified);
    EXPECT_TRUE(result.ci_index_certified);
    EXPECT_LT(result.ci_index_curvature1, 0.0);
    EXPECT_GE(result.ci_index_curvature2, 0.0);
    EXPECT_GT(result.ci_index_oracle_calls, 0);
    EXPECT_FALSE(result.neb_result.converged);
    EXPECT_NE(result.neb_result.stop_reason, GPNEBStopReason::Converged);
    EXPECT_FALSE(result.dimer_converged);
    OCINEBOracleCallLedger ledger;
    ledger.record(result);
    ledger.recordCertificate(result.ci_index_oracle_calls);
    const auto counts = ledger.reconcile(measured_calls);
    EXPECT_EQ(counts.validation, 0);
    EXPECT_GT(counts.outer, 0);
    EXPECT_EQ(counts.to_convergence, measured_calls);
}
}  // namespace

TEST(ClimbingImageIndexCertificate,
     BandRidgeDoesNotSuppressLocalIndexMeasurement)
{
    checkBandRidgeIndexMeasurement(false);
}

TEST(ClimbingImageIndexCertificate,
     DimerSaddleRetainsTheRequestedIndexCertificate)
{
    checkBandRidgeIndexMeasurement(true);
}

TEST(ClimbingImageIndexCertificate, IndexTwoStationaryPointIsNotCertified)
{
    // Negative curvature along both bonds, positive along the angle: index 2.
    const auto cert = runCertificate(Eigen::Vector3d(-4.0, -2.0, 3.0));
    ASSERT_TRUE(cert.evaluated) << cert.reason;
    EXPECT_TRUE(cert.verified) << "residuals " << cert.residual1 << " "
                               << cert.residual2 << " rounds " << cert.rounds;
    EXPECT_LT(cert.oracle_curvature1, 0.0);
    EXPECT_LT(cert.oracle_curvature2, 0.0);
    EXPECT_FALSE(cert.certified);
    ASSERT_EQ(cert.displaced_positions.size(), 9);
    EXPECT_NEAR((cert.displaced_positions - anchor()).norm(), 0.1, 1e-9)
        << "the image leaves the point by max_move along the offending mode";
    EXPECT_EQ(cert.oracle_calls, 2 * cert.rounds);
}

TEST(ClimbingImageIndexCertificate, IndexOneSaddleIsCertified)
{
    // Negative along the first bond only: a first-order saddle.
    const auto cert = runCertificate(Eigen::Vector3d(-4.0, 2.0, 3.0));
    ASSERT_TRUE(cert.evaluated) << cert.reason;
    EXPECT_TRUE(cert.verified) << "residuals " << cert.residual1 << " "
                               << cert.residual2 << " rounds " << cert.rounds;
    EXPECT_LT(cert.oracle_curvature1, 0.0);
    EXPECT_GE(cert.oracle_curvature2, 0.0);
    EXPECT_TRUE(cert.certified);
    EXPECT_EQ(cert.displaced_positions.size(), 0);
}

class UnresolvedSecondCurvature : public ::testing::TestWithParam<double> { };

TEST_P(UnresolvedSecondCurvature, DoesNotCertifyIndexOne)
{
    // A flat second curvature stays within the resolution of every
    // affordable stencil: neither sign is certified, as the validation
    // stencil refuses an unresolved mode, and the reason says so.
    const auto cert = runCertificate(Eigen::Vector3d(-4.0, GetParam(), 3.0));
    ASSERT_TRUE(cert.evaluated) << cert.reason;
    ASSERT_TRUE(cert.verified) << cert.reason;
    ASSERT_LT(cert.oracle_curvature1, -cert.residual1 / 1e-3);
    ASSERT_LE(std::abs(cert.oracle_curvature2), cert.residual2 / 1e-3);
    EXPECT_FALSE(cert.certified);
    EXPECT_NE(cert.reason.find("unresolved"), std::string::npos) << cert.reason;
}

TEST_P(UnresolvedSecondCurvature, DoesNotDisplaceWithoutAResolvedEscapeMode)
{
    const auto cert = runCertificate(Eigen::Vector3d(-4.0, GetParam(), 3.0));
    ASSERT_TRUE(cert.verified) << cert.reason;
    EXPECT_EQ(cert.displaced_positions.size(), 0)
        << "An unresolved second curvature supplies no additional unstable "
           "mode.";
}

INSTANTIATE_TEST_SUITE_P(SoftPhysicalMode, UnresolvedSecondCurvature,
                         ::testing::Values(-1e-12, 0.0, 1e-12));

TEST(ClimbingImageIndexCertificate,
     ForceConvergenceDoesNotRequestExtraOracleRows)
{
    using namespace gpr::neb;
    const Eigen::VectorXd x0 = anchor();
    gpr::EigenMatrix rows(3, x0.size());
    rows.row(0) = x0.transpose();
    rows.row(1) = x0.transpose();
    rows.row(2) = x0.transpose();
    rows(0, 0) -= 0.1;
    rows(2, 0) += 0.1;
    OCINEBResult result;
    result.neb_result.path = std::make_unique<NEBPath>(rows, 1.0);
    result.neb_result.converged = true;
    result.neb_result.max_energy_image = 1;
    for (int i = 0; i < rows.rows(); ++i) {
        auto& image = result.neb_result.path->image(i);
        image.energy = i == 1 ? 0.0 : -1.0;
        image.gradient = Eigen::VectorXd::Zero(x0.size());
        image.evaluated = true;
        image.is_climbing = i == 1;
    }
    ActiveLearningSession session;
    GPNEBConfig config;
    config.n_atoms = 3;
    EXPECT_FALSE(config.ci_index_certificate);
    EXPECT_FALSE(config.band_midpoint_certificate);
    int oracle_calls = 0;
    NEBOracle oracle = [&](const Eigen::VectorXd& x) {
        ++oracle_calls;
        return std::make_pair(2.0, Eigen::VectorXd::Zero(x.size()).eval());
    };
    certifyOCINEBResult(result, oracle, rows.row(0).transpose(),
                        rows.row(2).transpose(), 1, config, OCINEBConfig{},
                        session);
    EXPECT_TRUE(result.neb_result.converged);
    EXPECT_FALSE(result.band_midpoint_evaluated);
    EXPECT_FALSE(result.ci_index_evaluated);
    EXPECT_EQ(oracle_calls, 0);
    EXPECT_EQ(result.neb_result.oracle_calls, 0);
    EXPECT_EQ(result.ci_index_oracle_calls, 0);
}

TEST(ClimbingImageIndexCertificate,
     CiConvergenceDoesNotRequireNeighbouringImagesToConverge)
{
    using namespace gpr::neb;
    using gpr::geometry::PrimitiveInternal;
    const Eigen::VectorXd x0 = anchor();
    auto set = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        3, std::vector<char>{},
        std::vector<PrimitiveInternal>{PrimitiveInternal::bond(0, 1),
                                       PrimitiveInternal::bond(1, 2),
                                       PrimitiveInternal::angle(0, 1, 2)});
    const InternalOracle surface{set, Eigen::Vector3d(-40.0, 8.0, 12.0),
                                 set->values(x0)};
    NEBOracle oracle = [surface](const Eigen::VectorXd& x) {
        return surface(x);
    };
    const Eigen::Vector3d left =
        (x0.segment<3>(0) - x0.segment<3>(3)).normalized();
    const Eigen::Vector3d right =
        (x0.segment<3>(6) - x0.segment<3>(3)).normalized();
    const auto displaced = [&](double unstable, double stable) {
        Eigen::VectorXd x = x0;
        x.segment<3>(0) += unstable * left;
        x.segment<3>(6) += stable * right;
        return x;
    };
    gpr::EigenMatrix rows(5, 9);
    rows.row(0) = displaced(-0.8, 0.0).transpose();
    rows.row(1) = displaced(-0.4, 0.5).transpose();
    rows.row(2) = x0.transpose();
    rows.row(3) = displaced(0.4, 0.5).transpose();
    rows.row(4) = displaced(0.8, 0.0).transpose();
    ActiveLearningSession session;
    session.gp_setup = [x0](gpr::InputParameters& params,
                            gpr::AtomsConfiguration& cfg) {
        params = makeParams();
        cfg = makeConfig(x0);
    };
    session.initialise();
    OCINEBResult result;
    result.neb_result.path = std::make_unique<NEBPath>(rows, 1.0);
    result.neb_result.converged = true;
    result.neb_result.max_energy_image = 2;
    for (int i = 0; i < rows.rows(); ++i) {
        auto& image = result.neb_result.path->image(i);
        const auto [energy, gradient] = oracle(image.positions);
        image.energy = energy;
        image.gradient = gradient;
        image.evaluated = true;
        image.is_climbing = i == 2;
        session.appendObservation(image.positions, energy, gradient);
    }
    std::mt19937 rng(7);
    std::normal_distribution<double> noise(0.0, 0.02);
    for (int i = 0; i < 14; ++i) {
        Eigen::VectorXd x = x0;
        for (Eigen::Index j = 0; j < x.size(); ++j)
            x(j) += noise(rng);
        const auto [energy, gradient] = oracle(x);
        session.appendObservation(x, energy, gradient);
    }
    session.refitGP(true);
    GPNEBConfig config;
    config.n_atoms = 3;
    config.gp_setup = session.gp_setup;
    config.conv_tol = 0.05;
    ASSERT_TRUE(config.climbing_image_converged_only);
    config.ci_index_certificate = true;
    config.band_midpoint_certificate = true;
    certifyOCINEBResult(result, oracle, rows.row(0).transpose(),
                        rows.row(4).transpose(), 3, config, OCINEBConfig{},
                        session);
    ASSERT_TRUE(result.band_certificate_evaluated);
    EXPECT_GT(result.band_certificate_residual, 1.0);
    EXPECT_FALSE(result.band_certificate_holds);
    EXPECT_TRUE(result.band_midpoint_holds);
    EXPECT_TRUE(result.ci_index_verified);
    EXPECT_TRUE(result.ci_index_certified);
    EXPECT_TRUE(result.neb_result.converged);

    config.band_certificate_force_scale = 1.0;
    result.neb_result.converged = true;
    certifyOCINEBResult(result, oracle, rows.row(0).transpose(),
                        rows.row(4).transpose(), 3, config, OCINEBConfig{},
                        session);
    EXPECT_FALSE(result.neb_result.converged);
    EXPECT_TRUE(result.ci_index_certified);
}

TEST(ClimbingImageIndexCertificate,
     LanczosFindsTheNegativeModeTheSurrogateMissed)
{
    // Negative along the first bond and along the angle; the surrogate was
    // trained on bond stretches only and ranks the angle mode wrong. The
    // verified rank must come from the oracle: c2 < 0, not certified.
    const auto cert = runCertificate(Eigen::Vector3d(-4.0, 2.0, -3.0),
                                     /*radial_only=*/true);
    ASSERT_TRUE(cert.evaluated) << cert.reason;
    EXPECT_TRUE(cert.verified) << "residuals " << cert.residual1 << " "
                               << cert.residual2 << " steps " << cert.rounds;
    EXPECT_LT(cert.oracle_curvature1, 0.0);
    EXPECT_LT(cert.oracle_curvature2, 0.0)
        << "surrogate lambda2=" << cert.surrogate_lambda2;
    EXPECT_FALSE(cert.certified);
}

TEST(BandMidpointCertificate, RidgeHiddenBetweenTwoImagesFails)
{
    // A surrogate trained on four collinear points with energies 0, 0.1,
    // 1, 0: a band through the first, second and last of them has its
    // climbing image at 0.1 while the segment to the product crosses the
    // 1 eV ridge at its midpoint, so it fails; the band through the ridge
    // point holds.
    const Eigen::VectorXd x0 = anchor();
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = [x0](gpr::InputParameters& params,
                            gpr::AtomsConfiguration& cfg) {
        params = makeParams();
        cfg = makeConfig(x0);
    };
    session.initialise();
    Eigen::VectorXd dir = Eigen::VectorXd::Zero(9);
    dir(0) = 0.3;
    dir(6) = -0.2;
    const Eigen::VectorXd a = x0;
    const Eigen::VectorXd b = x0 + 0.5 * dir;
    const Eigen::VectorXd m = x0 + 0.75 * dir;
    const Eigen::VectorXd c = x0 + 1.0 * dir;
    const Eigen::VectorXd zero = Eigen::VectorXd::Zero(9);
    session.appendObservation(a, 0.0, zero);
    session.appendObservation(b, 0.1, zero);
    session.appendObservation(m, 1.0, zero);
    session.appendObservation(c, 0.0, zero);
    session.refitGP(/*reinit_seeds=*/true);

    gpr::EigenMatrix hidden(3, 9);
    hidden.row(0) = a.transpose();
    hidden.row(1) = b.transpose();
    hidden.row(2) = c.transpose();
    gpr::neb::NEBPath path_hidden(hidden, 1.0);
    path_hidden.image(0).energy = 0.0;
    path_hidden.image(1).energy = 0.1;
    path_hidden.image(2).energy = 0.0;
    const auto fails =
        gpr::neb::certifyBandMidpoints(session, path_hidden, /*force_tol=*/0.0);
    ASSERT_TRUE(fails.evaluated);
    EXPECT_FALSE(fails.holds);
    EXPECT_EQ(fails.worst_segment, 1);
    EXPECT_GT(fails.excess, 0.5);

    gpr::EigenMatrix through(3, 9);
    through.row(0) = a.transpose();
    through.row(1) = m.transpose();
    through.row(2) = c.transpose();
    gpr::neb::NEBPath path_through(through, 1.0);
    path_through.image(0).energy = 0.0;
    path_through.image(1).energy = 1.0;
    path_through.image(2).energy = 0.0;
    const auto holds = gpr::neb::certifyBandMidpoints(session, path_through,
                                                      /*force_tol=*/0.0);
    ASSERT_TRUE(holds.evaluated);
    EXPECT_TRUE(holds.holds);
    EXPECT_LT(holds.excess, 0.0);
}

// A refusal on a midpoint no row has sampled is measured once: the oracle
// says the surrogate's hump is not there, the row corrects it, and the
// certificate holds. A measured midpoint above the climbing image confirms
// the ridge instead. The hump is the surrogate's own extrapolation between
// two rows whose gradients both point uphill into the gap, as the ZBL prior
// mean does between proton-transfer images; no row sits in the gap.
TEST(BandMidpointCertificate, UnsampledRidgeIsMeasuredBeforeItIsBelieved)
{
    const Eigen::VectorXd x0 = anchor();
    Eigen::VectorXd dir = Eigen::VectorXd::Zero(9);
    dir(0) = 0.3;
    dir(6) = -0.2;
    const Eigen::VectorXd u = dir.normalized();
    const Eigen::VectorXd a = x0;
    const Eigen::VectorXd b = x0 + 0.5 * dir;
    const Eigen::VectorXd c = x0 + 1.0 * dir;
    const Eigen::VectorXd zero = Eigen::VectorXd::Zero(9);
    auto make_session = [&](gpr::neb::ActiveLearningSession& session) {
        session.gp_setup = [x0](gpr::InputParameters& params,
                                gpr::AtomsConfiguration& cfg) {
            params = makeParams();
            cfg = makeConfig(x0);
        };
        session.initialise();
        session.appendObservation(a, 0.0, zero);
        // Energy rises out of b along the chord and rises out of c back
        // along it: the surrogate interpolates a hump between them.
        session.appendObservation(b, 0.1, Eigen::VectorXd(-6.0 * u));
        session.appendObservation(c, 0.0, Eigen::VectorXd(6.0 * u));
        session.refitGP(/*reinit_seeds=*/true);
    };
    gpr::EigenMatrix rows(3, 9);
    rows.row(0) = a.transpose();
    rows.row(1) = b.transpose();
    rows.row(2) = c.transpose();
    gpr::neb::NEBPath path(rows, 1.0);
    path.image(0).energy = 0.0;
    path.image(1).energy = 0.1;
    path.image(2).energy = 0.0;

    gpr::neb::ActiveLearningSession session;
    make_session(session);
    const auto surrogate_only =
        gpr::neb::certifyBandMidpoints(session, path, /*force_tol=*/0.0);
    ASSERT_TRUE(surrogate_only.evaluated);
    ASSERT_FALSE(surrogate_only.holds) << "excess=" << surrogate_only.excess;
    ASSERT_GE(surrogate_only.worst_segment, 0);

    // The oracle knows no hump: the gap sits below the climbing image.
    int calls = 0;
    gpr::neb::NEBOracle flat = [&](const Eigen::VectorXd&) {
        return std::make_pair(-0.05, Eigen::VectorXd(Eigen::VectorXd::Zero(9)));
    };
    const auto held = gpr::neb::certifyBandMidpointsMeasured(
        session, path, /*force_tol=*/0.0, flat, /*max_measurements=*/2, &calls);
    ASSERT_TRUE(held.evaluated);
    EXPECT_TRUE(held.holds) << "excess=" << held.excess;
    EXPECT_FALSE(held.true_ridge);
    EXPECT_GE(held.measurements, 1);
    EXPECT_EQ(calls, held.measurements);

    // The oracle confirms the ridge: one row, refusal stands.
    gpr::neb::ActiveLearningSession session2;
    make_session(session2);
    int calls2 = 0;
    gpr::neb::NEBOracle ridge = [&](const Eigen::VectorXd&) {
        return std::make_pair(0.9, Eigen::VectorXd(Eigen::VectorXd::Zero(9)));
    };
    const auto refused = gpr::neb::certifyBandMidpointsMeasured(
        session2, path, /*force_tol=*/0.0, ridge, /*max_measurements=*/3,
        &calls2);
    ASSERT_TRUE(refused.evaluated);
    EXPECT_FALSE(refused.holds);
    EXPECT_TRUE(refused.true_ridge);
    EXPECT_GE(refused.measurements, 1);
    EXPECT_LE(refused.measurements, 3);
    EXPECT_EQ(calls2, refused.measurements);

    // A hump the in-plane relaxation slides off into an unsampled valley is
    // verified too: the gradients carry a component off the chord, the
    // relaxed midpoint drops below the climbing image on the surrogate, and
    // the oracle there says otherwise.
    Eigen::VectorXd w = Eigen::VectorXd::Zero(9);
    w(1) = 1.0;
    w -= w.dot(u) * u;
    w.normalize();
    gpr::neb::ActiveLearningSession session3;
    session3.gp_setup = session.gp_setup;
    session3.initialise();
    session3.appendObservation(a, 0.0, zero);
    session3.appendObservation(b, 0.1, Eigen::VectorXd(-6.0 * u + 6.0 * w));
    session3.appendObservation(c, 0.0, Eigen::VectorXd(6.0 * u + 6.0 * w));
    session3.refitGP(/*reinit_seeds=*/true);
    const auto relaxed =
        gpr::neb::certifyBandMidpoints(session3, path, /*force_tol=*/0.05);
    ASSERT_TRUE(relaxed.evaluated);
    if (relaxed.holds) {
        ASSERT_GE(relaxed.worst_segment, 0);
        EXPECT_GT(relaxed.raw_excess, 0.0);
        int calls3 = 0;
        const auto verified = gpr::neb::certifyBandMidpointsMeasured(
            session3, path, /*force_tol=*/0.05, ridge, /*max_measurements=*/3,
            &calls3);
        EXPECT_FALSE(verified.holds);
        EXPECT_TRUE(verified.true_ridge);
        EXPECT_GE(verified.measurements, 1);
        EXPECT_EQ(calls3, verified.measurements);
        // The refusal is the corrected surrogate's, not the single energy's.
    }
}

TEST(ClimbingImageIndexCertificateTest, BandMidpointsRelaxOffACornerCut)
{
    // A curved valley: atom 0 moves in the xy plane on E = k/2 (r-1)^2 +
    // h sin^2(2 theta), whose minimum-energy path is the unit arc with a
    // barrier h at theta = 45 deg. Three images on the arc at 0, 45 and 90
    // degrees: the chord midpoints sit at r = cos(22.5 deg) = 0.924 inside
    // the arc, where the wall alone is k/2 (0.076)^2 = 0.116 eV, above the
    // 0.05 eV climbing image. That is a corner cut, not a ridge; relaxed in
    // the plane perpendicular to the chord the midpoint returns to the arc
    // at h sin^2(45 deg) = 0.025 eV and the certificate holds. (The wall is
    // soft enough for a 65-point grid fit of the surrogate to be faithful.)
    const double k = 40.0;
    const double h = 0.05;
    auto energy = [&](double x, double y) {
        const double r = std::hypot(x, y);
        const double th = std::atan2(y, x);
        const double s = std::sin(2.0 * th);
        return 0.5 * k * (r - 1.0) * (r - 1.0) + h * s * s;
    };
    auto gradient = [&](double x, double y, double& gx, double& gy) {
        const double r = std::hypot(x, y);
        const double th = std::atan2(y, x);
        const double dEdr = k * (r - 1.0);
        const double dEdth = 2.0 * h * std::sin(4.0 * th);
        gx = dEdr * std::cos(th) - dEdth * std::sin(th) / r;
        gy = dEdr * std::sin(th) + dEdth * std::cos(th) / r;
    };
    auto point = [](double x, double y) {
        Eigen::VectorXd p(9);
        p << x, y, 0.0, 0.0, 0.0, 3.0, 0.0, 3.0, 0.0;
        return p;
    };
    const Eigen::VectorXd x0 = point(1.0, 0.0);
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = [x0](gpr::InputParameters& params,
                            gpr::AtomsConfiguration& cfg) {
        params = makeParams();
        params.max_iter.value = 60;
        // A physical noise floor (1e-4 eV^2, the boards' oracle noise): the
        // relaxation trusts the surrogate only where its posterior variance
        // is at or below this, which is what keeps it out of surrogate holes.
        params.sigma2.value = 1e-4;
        params.gp_sigma2.value = 1e-4;
        cfg = makeConfig(x0);
    };
    session.initialise();
    for (double r: {0.90, 0.95, 1.0, 1.05, 1.10}) {
        for (int j = 0; j <= 12; ++j) {
            const double th = j * (0.5 * M_PI / 12.0);
            const double x = r * std::cos(th);
            const double y = r * std::sin(th);
            Eigen::VectorXd g = Eigen::VectorXd::Zero(9);
            gradient(x, y, g(0), g(1));
            session.appendObservation(point(x, y), energy(x, y), g);
        }
    }
    session.refitGP(/*reinit_seeds=*/true);

    gpr::EigenMatrix arc(3, 9);
    arc.row(0) = point(1.0, 0.0).transpose();
    arc.row(1) = point(std::sqrt(0.5), std::sqrt(0.5)).transpose();
    arc.row(2) = point(0.0, 1.0).transpose();
    gpr::neb::NEBPath path(arc, 1.0);
    path.image(0).energy = energy(1.0, 0.0);
    path.image(1).energy = energy(std::sqrt(0.5), std::sqrt(0.5));
    path.image(2).energy = energy(0.0, 1.0);
    ASSERT_NEAR(path.image(1).energy, h, 1e-12);

    const auto raw = gpr::neb::certifyBandMidpoints(session, path,
                                                    /*force_tol=*/0.0);
    ASSERT_TRUE(raw.evaluated);
    EXPECT_FALSE(raw.holds) << "the raw chord midpoint cuts the corner";
    EXPECT_GT(raw.excess, 0.03);

    // The relaxation descends from the corner cut toward the arc but only
    // through points the surrogate knows at least as well as the midpoint
    // (posterior variance no larger than there); a 65-point grid fit does
    // not know the radial line between its rows that well, so the descent
    // stops short of the arc here and the assertion is on the descent, not
    // on the verdict. On the board's surrogates, trained along the band,
    // the same relaxation cleared the 04_ch3o corner cuts that had cost four
    // refinement passes.
    const auto relaxed = gpr::neb::certifyBandMidpoints(session, path,
                                                        /*force_tol=*/0.05);
    ASSERT_TRUE(relaxed.evaluated);
    EXPECT_EQ(relaxed.worst_segment, raw.worst_segment);
    EXPECT_NEAR(relaxed.raw_excess, raw.excess, 1e-12);
    EXPECT_LT(relaxed.excess, raw.excess);
    EXPECT_GT(relaxed.excess, -h);
    ASSERT_EQ(relaxed.segment_variance.size(), raw.segment_variance.size());
    for (std::size_t i = 0; i < relaxed.segment_variance.size(); ++i) {
        EXPECT_LE(relaxed.segment_variance[i],
                  std::max(session.gp.getSigma2(), raw.segment_variance[i]));
        const Eigen::VectorXd chord = arc.row(i + 1) - arc.row(i);
        const Eigen::VectorXd midpoint = 0.5 * (arc.row(i + 1) + arc.row(i));
        EXPECT_NEAR(chord.dot(relaxed.segment_position[i] - midpoint), 0.0,
                    1e-12);
    }
}

namespace {

// E = 1/2 k1 d1^2 + (-a d2^2 + b d2^4) + 1/2 k3 d3^2 on (r01, r12, theta):
// the anchor is an index-2 stationary point (k1 < 0, curvature -2a along
// d2) and the two index-1 saddles sit at d2 = +-sqrt(a / 2b), where the
// d2 curvature is +4a.
struct DoubleWellOracle {
    std::shared_ptr<gpr::geometry::InternalCoordinateSet> set;
    Eigen::Vector3d q0;
    double k1, a, b, k3;
    std::pair<double, Eigen::VectorXd> operator()(
        const Eigen::VectorXd& x) const
    {
        const Eigen::VectorXd q = set->values(x);
        const Eigen::MatrixXd J = set->jacobian(x);
        const Eigen::Vector3d d = q - q0;
        const double e = 0.5 * k1 * d(0) * d(0) - a * d(1) * d(1) +
                         b * std::pow(d(1), 4) + 0.5 * k3 * d(2) * d(2);
        Eigen::Vector3d dq;
        dq << k1 * d(0), -2.0 * a * d(1) + 4.0 * b * std::pow(d(1), 3),
            k3 * d(2);
        return {e, Eigen::VectorXd(J.transpose() * dq)};
    }
};

}  // namespace

// The search must leave the index-two point and reach an index-one saddle.
TEST(ClimbingImageIndexCertificateTest,
     RefusedIndexTwoPointEscapesToTheSaddleWithTheGpDimer)
{
    using gpr::geometry::PrimitiveInternal;
    auto set = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        3, std::vector<char>{},
        std::vector<PrimitiveInternal>{PrimitiveInternal::bond(0, 1),
                                       PrimitiveInternal::bond(1, 2),
                                       PrimitiveInternal::angle(0, 1, 2)});
    const Eigen::VectorXd x0 = anchor();
    const double a = 1.0, b = 64.0;
    DoubleWellOracle oracle{set, set->values(x0), -4.0, a, b, 2.0};
    int calls = 0;
    gpr::neb::NEBOracle neb_oracle = [&](const Eigen::VectorXd& x) {
        ++calls;
        return oracle(x);
    };
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = [x0](gpr::InputParameters& params,
                            gpr::AtomsConfiguration& cfg) {
        params = makeParams();
        cfg = makeConfig(x0);
    };
    session.initialise();
    // The fixture's parameters fit hyperparameters on a five-row
    // farthest-point subset (the gprd convention); the escape's rows then
    // refit theta on a different five rows every phase and the surrogate
    // never learns the quartic wall. Fit on every row.
    session.gp.setOptimizationSubsetHistory(0);
    std::mt19937 rng(11);
    std::normal_distribution<double> noise(0.0, 0.08);
    for (int s = 0; s < 14; ++s) {
        Eigen::VectorXd x = x0;
        if (s > 0)
            for (Eigen::Index i = 0; i < x.size(); ++i)
                x(i) += noise(rng);
        const auto [e, g] = oracle(x);
        session.appendObservation(x, e, g);
    }
    session.refitGP(/*reinit_seeds=*/true);
    const auto [e0, g0] = oracle(x0);
    const auto cert = gpr::neb::certifyClimbingImageIndex(
        neb_oracle, session, x0, e0, g0, 1e-3, 0.1, 0.05);
    ASSERT_TRUE(cert.evaluated);
    ASSERT_FALSE(cert.certified);
    ASSERT_EQ(cert.displaced_positions.size(), x0.size());

    const auto [e_d, g_d] = oracle(cert.displaced_positions);
    session.appendObservation(cert.displaced_positions, e_d, g_d);
    // A band's surrogate carries rows along the reaction path on both
    // sides of the refused point; without them the toy surrogate
    // extrapolates the anchor's quadratic past the saddle and the dimer
    // spends tens of phases learning the quartic wall. Give it the rows a
    // band would have: along the offending mode, past both saddles.
    {
        const Eigen::VectorXd& mode =
            (cert.oracle_curvature2 < 0.0) ? cert.mode2 : cert.mode1;
        for (const double s: {-0.2, -0.15, -0.1, -0.05, 0.05, 0.1, 0.15, 0.2}) {
            const Eigen::VectorXd x = x0 + s * mode;
            const auto [e, g] = oracle(x);
            session.appendObservation(x, e, g);
        }
        session.refitGP(/*reinit_seeds=*/false);
    }
    gpr::neb::OCINEBConfig oci;
    oci.force_tolerance = 0.05;
    if (const char* beta = std::getenv("GPR_TEST_KAPPA_DIMER_BETA"))
        oci.dimer_kappa_beta = std::stod(beta);
    ASSERT_TRUE(std::isfinite(oci.dimer_kappa_beta));
    ASSERT_GE(oci.dimer_kappa_beta, 0.0);
    RecordProperty("dimer_kappa_beta", std::to_string(oci.dimer_kappa_beta));
    gpr::neb::GPNEBConfig neb;
    neb.gp_setup = session.gp_setup;
    neb.conv_tol = 0.05;
    calls = 0;
    const auto esc = gpr::neb::runIndexEscapeGpDimer(
        oci, neb, session, neb_oracle, cert.displaced_positions, e_d, g_d,
        cert.mode1, e0);
    RecordProperty("oracle_calls", std::to_string(esc.oracle_calls));
    RecordProperty("true_force", std::to_string(esc.force));
    RecordProperty("dimer_phases", std::to_string(esc.phases));
    ASSERT_TRUE(esc.converged)
        << "force=" << esc.force << " phases=" << esc.phases
        << " calls=" << esc.oracle_calls;
    ASSERT_EQ(esc.positions.size(), x0.size());
    const Eigen::Vector3d d = set->values(esc.positions) - set->values(x0);
    // The dimer slid down the offending mode to an index-1 saddle.
    EXPECT_NEAR(std::abs(d(1)), std::sqrt(a / (2.0 * b)), 0.03);
    EXPECT_LT(std::abs(d(0)), 0.03);
    EXPECT_LT(oracle(esc.positions).second.norm(), 0.05);
    EXPECT_LT(esc.curvature, 0.0);
    // The toy's energies are 1e-3 eV, so the MAP amplitude anchor of the
    // dimer's row subset swings between phases and the warm theta is
    // re-seeded often. One thread and two threads both certify. The
    // rgmin escapes are 32 calls over 13 phases and 48 calls over 20
    // phases, both inside the window below. The two-thread run is
    // registered beside this one.
    EXPECT_EQ(calls, esc.oracle_calls);
    EXPECT_LE(esc.oracle_calls, 64);
    EXPECT_LE(esc.phases, 30);
    // The saddle now certifies.
    const auto [e_s, g_s] = oracle(esc.positions);
    const auto cert2 = gpr::neb::certifyClimbingImageIndex(
        neb_oracle, session, esc.positions, e_s, g_s, 1e-3, 0.1, 0.05);
    EXPECT_TRUE(cert2.certified)
        << "evaluated=" << cert2.evaluated << " verified=" << cert2.verified
        << " c1=" << cert2.oracle_curvature1
        << " c2=" << cert2.oracle_curvature2 << " d=" << d.transpose()
        << " force=" << esc.force << " phases=" << esc.phases;
}

// Bounded escape from the refused index-two point: the search keeps the
// session's rows (it is the band's model), appends every row it buys, and
// never returns the refused point itself as a converged saddle (a force-
// converged midpoint with two negative surrogate curvatures steps along
// the second mode instead of stopping).
TEST(ClimbingImageIndexCertificateTest,
     RefusedIndexTwoPointEscapeKeepsRowsAndRejectsTheRefusedPoint)
{
    using gpr::geometry::PrimitiveInternal;
    auto set = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        3, std::vector<char>{},
        std::vector<PrimitiveInternal>{PrimitiveInternal::bond(0, 1),
                                       PrimitiveInternal::bond(1, 2),
                                       PrimitiveInternal::angle(0, 1, 2)});
    const Eigen::VectorXd x0 = anchor();
    const double a = 1.0, b = 64.0;
    DoubleWellOracle oracle{set, set->values(x0), -4.0, a, b, 2.0};
    int calls = 0;
    gpr::neb::NEBOracle neb_oracle = [&](const Eigen::VectorXd& x) {
        ++calls;
        return oracle(x);
    };
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = [x0](gpr::InputParameters& params,
                            gpr::AtomsConfiguration& cfg) {
        params = makeParams();
        cfg = makeConfig(x0);
    };
    session.initialise();
    session.gp.setOptimizationSubsetHistory(0);
    std::mt19937 rng(11);
    std::normal_distribution<double> noise(0.0, 0.08);
    for (int s = 0; s < 14; ++s) {
        Eigen::VectorXd x = x0;
        if (s > 0)
            for (Eigen::Index i = 0; i < x.size(); ++i)
                x(i) += noise(rng);
        const auto [e, g] = oracle(x);
        session.appendObservation(x, e, g);
    }
    session.refitGP(/*reinit_seeds=*/true);
    const auto [e0, g0] = oracle(x0);
    const auto cert = gpr::neb::certifyClimbingImageIndex(
        neb_oracle, session, x0, e0, g0, 1e-3, 0.1, 0.05);
    ASSERT_TRUE(cert.evaluated);
    ASSERT_FALSE(cert.certified);
    ASSERT_EQ(cert.displaced_positions.size(), x0.size());
    const auto [e_d, g_d] = oracle(cert.displaced_positions);
    session.appendObservation(cert.displaced_positions, e_d, g_d);
    {
        const Eigen::VectorXd& mode =
            (cert.oracle_curvature2 < 0.0) ? cert.mode2 : cert.mode1;
        for (const double s: {-0.2, -0.15, -0.1, -0.05, 0.05, 0.1, 0.15, 0.2}) {
            const Eigen::VectorXd x = x0 + s * mode;
            const auto [e, g] = oracle(x);
            session.appendObservation(x, e, g);
        }
        session.refitGP(/*reinit_seeds=*/false);
    }
    const Eigen::Index rows_before = session.training_obs.R.rows();
    gpr::neb::OCINEBConfig oci;
    oci.force_tolerance = 0.05;
    oci.dimer_max_phases = 6;
    gpr::neb::GPNEBConfig neb;
    neb.gp_setup = session.gp_setup;
    neb.conv_tol = 0.05;
    calls = 0;
    const auto esc = gpr::neb::runIndexEscapeGpDimer(
        oci, neb, session, neb_oracle, cert.displaced_positions, e_d, g_d,
        cert.mode1, e0);
    EXPECT_LE(esc.phases, 6);
    EXPECT_EQ(calls, esc.oracle_calls);
    EXPECT_GE(session.training_obs.R.rows(), rows_before);
    if (esc.converged) {
        ASSERT_EQ(esc.positions.size(), x0.size());
        // Never the refused point itself.
        EXPECT_GT((esc.positions - x0).norm(), 0.02);
        EXPECT_LT(esc.force, 0.05);
        EXPECT_LT(esc.energy, e0);
    }
}

TEST(ClimbingImageIndexCertificateTest,
     IndexEscapeCurvatureMatchesTheDispatchedGradient)
{
    using gpr::geometry::PrimitiveInternal;
    auto set = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        3, std::vector<char>{},
        std::vector<PrimitiveInternal>{PrimitiveInternal::bond(0, 1),
                                       PrimitiveInternal::bond(1, 2),
                                       PrimitiveInternal::angle(0, 1, 2)});
    const Eigen::VectorXd x0 = anchor();
    DoubleWellOracle oracle{set, set->values(x0), -4.0, 1.0, 64.0, 2.0};
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = [x0](gpr::InputParameters& params,
                            gpr::AtomsConfiguration& cfg) {
        params = makeParams();
        cfg = makeConfig(x0);
    };
    session.initialise();
    session.gp.setOptimizationSubsetHistory(0);
    std::mt19937 rng(11);
    std::normal_distribution<double> noise(0.0, 0.08);
    for (int row = 0; row < 14; ++row) {
        Eigen::VectorXd x = x0;
        if (row > 0)
            for (Eigen::Index i = 0; i < x.size(); ++i)
                x(i) += noise(rng);
        const auto [energy, gradient] = oracle(x);
        session.appendObservation(x, energy, gradient);
    }
    session.refitGP(true);
    const auto [energy, gradient] = oracle(x0);
    const auto certificate = gpr::neb::certifyClimbingImageIndex(
        oracle, session, x0, energy, gradient, 1e-3, 0.1, 0.05);
    ASSERT_FALSE(certificate.certified);
    ASSERT_EQ(certificate.displaced_positions.size(), x0.size());
    const auto [seed_energy, seed_gradient] =
        oracle(certificate.displaced_positions);
    session.appendObservation(certificate.displaced_positions, seed_energy,
                              seed_gradient);
    for (const double offset:
         {-0.2, -0.15, -0.1, -0.05, 0.05, 0.1, 0.15, 0.2}) {
        const Eigen::VectorXd x = x0 + offset * certificate.mode2;
        const auto [e, g] = oracle(x);
        session.appendObservation(x, e, g);
    }
    session.refitGP(false);
    const char* audit_path = std::getenv("GPR_INDEX_ESCAPE_AUDIT");
    std::ofstream audit;
    if (audit_path != nullptr) {
        audit.open(audit_path);
        ASSERT_TRUE(audit.good());
        audit << std::setprecision(17);
        audit << "theta " << session.gp.packInlaHyperparameters().transpose()
              << '\n';
        audit << "output_transform " << session.gp.outputMean() << ' '
              << session.gp.outputScale() << '\n';
        audit << "likelihood " << session.gp.getLikGaussian().getSigma2()
              << '\n';
        const auto dump = [&](const char* label,
                              const gpr::Observation& values) {
            for (Eigen::Index row = 0; row < values.R.rows(); ++row)
                audit << label << ' ' << row << ' ' << values.R.row(row) << ' '
                      << values.E.data()[row] << ' ' << values.G.row(row)
                      << '\n';
        };
        dump("training", session.training_obs);
        gpr::Observation fitted;
        fitted.R = session.training_obs.R;
        session.gp.calculatePotentialDispatched(fitted);
        dump("fitted", fitted);
        audit << "oracle_modes " << certificate.oracle_curvature1 << ' '
              << certificate.oracle_curvature2 << '\n';
    }
    for (const double offset: {-0.02, 0.0, 0.02}) {
        SCOPED_TRACE(offset);
        const Eigen::VectorXd x =
            certificate.displaced_positions + offset * certificate.mode1;
        gpr::GaussianProcessRegression::PreparedHssvdHessianVector prepared;
        ASSERT_TRUE(
            session.gp.prepareMeanHessianVectorHssvd(x.transpose(), prepared));
        Eigen::MatrixXd analytic;
        ASSERT_TRUE(session.gp.applyMeanHessianBlockHssvd(
            prepared, Eigen::MatrixXd::Identity(x.size(), x.size()), analytic));
        constexpr double step = 1e-6;
        gpr::Observation queries;
        queries.R = x.transpose().replicate(2 * x.size(), 1);
        for (Eigen::Index axis = 0; axis < x.size(); ++axis) {
            queries.R(2 * axis, axis) += step;
            queries.R(2 * axis + 1, axis) -= step;
        }
        session.gp.calculatePotentialDispatched(queries);
        Eigen::MatrixXd reference(x.size(), x.size());
        for (Eigen::Index axis = 0; axis < x.size(); ++axis)
            reference.col(axis) =
                (queries.G.row(2 * axis) - queries.G.row(2 * axis + 1))
                    .transpose() /
                (2.0 * step);
        const double scale = std::max(1.0, reference.norm());
        EXPECT_LE((analytic - reference).norm(), 1e-5 * scale);
        EXPECT_LE((analytic - analytic.transpose()).norm(), 1e-8 * scale);
        if (audit.is_open()) {
            for (Eigen::Index axis = 0; axis < x.size(); ++axis) {
                const Eigen::VectorXd plus =
                    queries.R.row(2 * axis).transpose();
                const Eigen::VectorXd minus =
                    queries.R.row(2 * axis + 1).transpose();
                const Eigen::VectorXd true_hv =
                    (oracle(plus).second - oracle(minus).second) / (2.0 * step);
                audit << "hessian " << offset << ' ' << axis << ' '
                      << analytic.col(axis).transpose() << ' '
                      << true_hv.transpose() << '\n';
            }
        }
    }
    if (audit.is_open()) {
        gpr::Observation query;
        query.R = session.training_obs.R;
        const Eigen::Index seed_row = query.R.rows();
        query.R.conservativeResize(seed_row + 19, query.R.cols());
        const Eigen::VectorXd seed = certificate.displaced_positions;
        query.R.row(seed_row) = seed.transpose();
        for (Eigen::Index axis = 0; axis < seed.size(); ++axis) {
            query.R.row(seed_row + 1 + 2 * axis) = seed.transpose();
            query.R(seed_row + 1 + 2 * axis, axis) += 1e-6;
            query.R.row(seed_row + 2 + 2 * axis) = seed.transpose();
            query.R(seed_row + 2 + 2 * axis, axis) -= 1e-6;
        }
        session.gp.calculatePotentialDispatched(query);
        for (Eigen::Index row = 0; row < query.R.rows(); ++row)
            audit << "hssvd_query " << row << ' ' << query.R.row(row) << ' '
                  << query.E.data()[row] << ' ' << query.G.row(row) << '\n';
        session.gp.setHssvdBackend(false);
        session.gp.updateModelWithFullData(session.training_obs);
        session.gp.calculatePotentialDispatched(query);
        for (Eigen::Index row = 0; row < query.R.rows(); ++row)
            audit << "dense_query " << row << ' ' << query.R.row(row) << ' '
                  << query.E.data()[row] << ' ' << query.G.row(row) << '\n';
        aux::AuxiliaryFunctionality auxiliary;
        gpr::EigenMatrix inputs;
        Eigen::VectorXd indices, targets;
        auxiliary.assembleMatrixOfRepetitiveCoordinates(session.training_obs.R,
                                                        inputs, indices);
        auxiliary.assembleVectorFromEnergyAndGradient(session.training_obs,
                                                      targets);
        targets.head(session.training_obs.E.size()).array() -=
            session.gp.outputMean();
        targets /= session.gp.outputScale();
        const Eigen::VectorXd theta = session.gp.packInlaHyperparameters();
        for (const bool hssvd: {false, true}) {
            session.gp.setHssvdBackend(hssvd);
            for (const double length_factor: {1.0, 2.0, 4.0, 8.0, 16.0}) {
                Eigen::VectorXd trial = theta;
                trial(1) += std::log(length_factor);
                double value = 0.0;
                Eigen::VectorXd derivative;
                gpr::EnergyAndGradient objective(value, derivative);
                session.gp.evaluateEnergyAndGradient(trial, inputs, indices,
                                                     targets, objective);
                audit << "objective " << hssvd << ' ' << trial.transpose()
                      << ' ' << value << ' ' << derivative.transpose() << '\n';
                for (Eigen::Index axis = 0; axis < trial.size(); ++axis) {
                    Eigen::VectorXd plus = trial, minus = trial;
                    constexpr double delta = 1e-4;
                    plus(axis) += delta;
                    minus(axis) -= delta;
                    session.gp.evaluateEnergyAndGradient(plus, inputs, indices,
                                                         targets, objective);
                    const double positive = value;
                    session.gp.evaluateEnergyAndGradient(minus, inputs, indices,
                                                         targets, objective);
                    audit << "objective_fd " << hssvd << ' '
                          << trial.transpose() << ' ' << axis << ' '
                          << (positive - value) / (2.0 * delta) << '\n';
                }
            }
        }
    }
}

TEST(ClimbingImageIndexCertificate, MinimumEscapeAllowsAnUphillSaddle)
{
    const auto certificate = runCertificate(Eigen::Vector3d(2.0, 3.0, 4.0));
    ASSERT_TRUE(certificate.verified) << certificate.reason;
    ASSERT_GT(certificate.oracle_curvature1, 0.0);
    ASSERT_FALSE(certificate.certified);
    ASSERT_EQ(certificate.displaced_positions.size(), anchor().size());
    EXPECT_EQ(certificate.escapeEnergyCeiling(-2166.5349888737305),
              std::numeric_limits<double>::infinity());
}

TEST(ClimbingImageIndexCertificate, HigherIndexEscapeRetainsTheDownhillBound)
{
    const auto certificate = runCertificate(Eigen::Vector3d(-4.0, -2.0, 3.0));
    ASSERT_TRUE(certificate.verified) << certificate.reason;
    ASSERT_LT(certificate.oracle_curvature2, 0.0);
    ASSERT_FALSE(certificate.certified);
    EXPECT_DOUBLE_EQ(certificate.escapeEnergyCeiling(-8.25), -8.25);
}

TEST(ClimbingImageIndexCertificate, UnverifiedIndexCannotImposeAnEnergyCeiling)
{
    gpr::neb::ClimbingImageIndexCertificate certificate;
    certificate.oracle_curvature1 = -2.0;
    certificate.oracle_curvature2 = -1.0;
    EXPECT_EQ(certificate.escapeEnergyCeiling(-8.25),
              std::numeric_limits<double>::infinity());
}

TEST(ClimbingImageIndexCertificate, RefutedCertificateDoesNotReportConverged)
{
    gpr::neb::OCINEBResult result;
    result.neb_result.converged = true;
    result.ci_index_evaluated = true;
    result.ci_index_verified = true;
    result.ci_index_certified = false;
    EXPECT_TRUE(gpr::neb::ciIndexCertificateRefuted(result));
    EXPECT_FALSE(gpr::neb::ocinebReportsConverged(result));

    result.dimer_ran = true;
    result.dimer_converged = true;
    EXPECT_FALSE(gpr::neb::ocinebReportsConverged(result));

    result.ci_index_certified = true;
    EXPECT_FALSE(gpr::neb::ciIndexCertificateRefuted(result));
    EXPECT_TRUE(gpr::neb::ocinebReportsConverged(result));

    result.ci_index_certified = false;
    result.ci_index_verified = false;
    EXPECT_FALSE(gpr::neb::ciIndexCertificateRefuted(result));
    EXPECT_TRUE(gpr::neb::ocinebReportsConverged(result));
}
