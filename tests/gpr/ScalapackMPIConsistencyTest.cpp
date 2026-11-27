// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// MPI consistency test: verify that the ScaLAPACK backend produces
// numerically equivalent results regardless of the number of MPI ranks.
// Runs the full GP pipeline (training + prediction) and checks that
// energy, coordinates, and gradients match a reference to within
// floating-point tolerance (MPI_Allreduce reordering gives ~1e-12 diffs).

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "../../gpr/AtomicDimer.h"
#include "../../gpr/Enums.h"
#include "../../gpr/auxiliary/AdditionalFunctionality.h"
#include "../../gpr/auxiliary/ProblemSetUp.h"
#include "../../gpr/ml/GaussianProcessRegression.h"
#ifdef USE_RGMIN
#include "../../gpr/ml/RgminOpt.h"
#endif
#include "../../gpr/neb/GPNEB.h"
#include "../../gpr/neb/OCINEBController.h"
#include "../../gpr/optimization/StencilIndex.h"
#include "../../gpr/potentials/PotentialWrapper.h"
#include "../../managers/io/FileManager.h"
#include "../../structures/Structures.h"

namespace gpr {
extern double g_max_cond_k;
}

#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>

#include "../../gpr/linalg/DistributedState.h"
#include "../../gpr/linalg/MpiCollectives.h"
#include "../../gpr/linalg/MpiCommunicator.h"
#include "../../gpr/linalg/ScalapackPDPotrfInverse.h"
#include "../../gpr/linalg/TrainingCholesky.h"
#endif

namespace {

#ifdef GPR_LINALG_SCALAPACK
TEST(WeakNegativePairMPI, EightMeasurementsAreOwnedOnceAcrossRanks)
{
    gpr::linalg::DistributedState::instance().initialize();
    Eigen::VectorXd center(12);
    center << 0.0, 0.0, 0.0, 1.1, 0.1, 0.0, 0.2, 1.0, 0.1, 0.1, 0.3, 1.2;
    const Eigen::VectorXd masses = Eigen::VectorXd::Ones(4);
    const Eigen::MatrixXd rigid =
        gpr::optim::massWeightedRigidMotions(center, masses);
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(rigid, Eigen::ComputeFullU);
    const Eigen::MatrixXd basis = svd.matrixU().rightCols(6);
    Eigen::VectorXd values(6);
    values << -1.0, -0.001, 0.02, 0.1, 1.5, 2.0;
    const Eigen::MatrixXd hessian =
        basis * values.asDiagonal() * basis.transpose();
    int local_calls = 0;
    const auto oracle = [&](const Eigen::VectorXd& point) {
        ++local_calls;
        const Eigen::VectorXd delta = point - center;
        const Eigen::VectorXd gradient = hessian * delta;
        return std::pair<double, Eigen::VectorXd>{0.5 * delta.dot(gradient),
                                                  gradient};
    };
    const auto gradients = [&](const Eigen::MatrixXd& points) {
        return gpr::neb::detail::evaluateOwnedOraclePositions(points, oracle)
            .gradient;
    };
    const auto rejection = gpr::optim::rejectMeasuredNegativePair(
        hessian, center, masses, Eigen::VectorXd::Zero(12), 0.001, 0.05,
        gradients);
    EXPECT_TRUE(rejection.higher_order);
    EXPECT_EQ(gpr::neb::reduceOracleProviderCalls(local_calls), 8);
    int ranks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    EXPECT_GE(local_calls, 8 / ranks);
    EXPECT_LE(local_calls, (8 + ranks - 1) / ranks);
    double lower = 0.0, upper = 0.0;
    MPI_Allreduce(&rejection.upper, &lower, 1, MPI_DOUBLE, MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(&rejection.upper, &upper, 1, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
    EXPECT_DOUBLE_EQ(lower, upper);
    EXPECT_LT(upper, 0.0);
}

TEST(TrainingCholeskyMPI, FactorAndSolveMatchAcrossProcessGrids)
{
    struct ProductSelection {
        ProductSelection()
        {
            const char* library = std::getenv("GPR_TRAINING_PRODUCT_LIB");
            gpr::linalg::configureTrainingProductLibrary(library ? library
                                                                 : "");
        }
        ~ProductSelection()
        {
            gpr::linalg::configureTrainingProductLibrary("");
        }
    } selection;
    auto& state = gpr::linalg::DistributedState::instance();
    state.initialize();
    constexpr int n = 641;
    const Eigen::MatrixXd a =
        Eigen::MatrixXd::NullaryExpr(n, 173, [](int i, int j) {
            return std::sin((i + 1) * 0.17 + (j + 1) * 0.31 + 0.4);
        });
    Eigen::MatrixXd covariance = a * a.transpose();
    covariance.diagonal().array() += 0.25;
    Eigen::MatrixXd reference = covariance;
    ASSERT_TRUE(gpr::linalg::trainingCholeskyLower(reference));
    for (int block_size: {31, 64}) {
        state.configure(block_size, 0);
        int descriptor[9];
        Eigen::MatrixXd input = covariance;
        input.triangularView<Eigen::StrictlyUpper>().setConstant(
            std::numeric_limits<double>::quiet_NaN());
        auto values = state.scatter(input, n, n, descriptor);
        ASSERT_TRUE(gpr::linalg::trainingCholeskyDistributed(
            values.data(), descriptor, n, state));
        Eigen::MatrixXd lower = state.gather(values.data(), descriptor, n, n);
        lower.triangularView<Eigen::StrictlyUpper>().setZero();
        EXPECT_LT(
            (lower * lower.transpose() - covariance).norm() / covariance.norm(),
            1e-14);
        EXPECT_LT((lower - reference).norm() / reference.norm(), 1e-12);
        const Eigen::VectorXd rhs = Eigen::VectorXd::LinSpaced(n, -1.0, 1.0);
        Eigen::VectorXd solution =
            lower.triangularView<Eigen::Lower>().solve(rhs);
        lower.transpose().triangularView<Eigen::Upper>().solveInPlace(solution);
        EXPECT_LT((covariance * solution - rhs).norm() /
                      (covariance.norm() * solution.norm() + rhs.norm()),
                  1e-14);
    }
    state.configure(0, 0);
    gpr::linalg::ScalapackPDPotrfInverse inverse;
    ASSERT_TRUE(inverse.factorise(covariance));
    const Eigen::VectorXd rhs = Eigen::VectorXd::LinSpaced(n, -1.0, 1.0);
    const Eigen::VectorXd solution = inverse.solve(rhs);
    EXPECT_LT((covariance * solution - rhs).norm() /
                  (covariance.norm() * solution.norm() + rhs.norm()),
              1e-14);
}
#endif

class ScalapackMPIConsistencyTest : public ::testing::Test {
protected:
    gpr::InputParameters makeParams()
    {
        gpr::InputParameters p;
        p.dimer_sep.value = 0.01;
        p.method_rot.value = "LBFGS_alg";
        p.method_trans.value = "LBFGS_alg";
        p.param_trans.value[0] = 0.1;
        p.param_trans.value[1] = 0.1;
        p.T_dimer.value = 0.05;
        p.T_anglerot_init.value = 0.0873;
        p.T_anglerot_gp.value = 0.01;
        p.initrot_nogp.value = 0;
        p.num_iter_initrot.value = 2;
        p.num_iter_rot_gp.value = 2;
        p.divisor_T_dimer_gp.value = 10;
        p.disp_max.value = 0.5;
        p.ratio_at_limit.value = 0.666666666666667;
        p.num_bigiter.value = 2;
        p.num_iter.value = 3;
        p.islarge_num_iter.value = 2;
        p.eval_image1.value = 0;
        p.load_file.value = "none";
        p.save_file.value = "none";
        p.debug_level.value = 0;
        p.report_level.value = 0;
        p.debug_output_dir.value = "output";
        p.debug_output_file_R.value = "position";
        p.debug_output_file_E.value = "energy";
        p.debug_output_file_G.value = "gradient";
        p.debug_output_file_extension.value = "dat";
        p.debug_offset_from_mid_point.value = 3.0;
        p.debug_dy.value = 0.1;
        p.debug_dz.value = 0.1;
        p.cell_dimensions.value[0] = 10.0;
        p.cell_dimensions.value[1] = 0.0;
        p.cell_dimensions.value[2] = 0.0;
        p.cell_dimensions.value[3] = 0.0;
        p.cell_dimensions.value[4] = 10.0;
        p.cell_dimensions.value[5] = 0.0;
        p.cell_dimensions.value[6] = 0.0;
        p.cell_dimensions.value[7] = 0.0;
        p.cell_dimensions.value[8] = 10.0;
        p.gp_sigma2.value = 1e-8;
        p.jitter_sigma2.value = 1e-6;
        p.sigma2.value = 1e-8;
        p.magnSigma2.value = 0.0;
        p.constSigma2.value = 0.0;
        p.prior_mu.value = 0;
        p.prior_nu.value = 20;
        p.prior_s2.value = 1;
        p.optimization_alg.value = "SCG_opt";
        p.max_iter.value = 10;
        p.tolerance_func.value = 1e-4;
        p.tolerance_sol.value = 1e-4;
        p.lambda_limit.value = 1e20;
        p.lambda.value = 10.0;
        p.check_derivative.value = "false";
        p.i_dist.value = 0;
        p.i_run.value = 0;
        p.dist_sp.value[0] = 0.02;
        p.actdist_fro.value = -1;
        p.es_threshold.value = 1.2;
        p.es_dist_metric.value = DistanceMetricType::EMD;
        p.fps_metric.value = DistanceMetricType::EMD;
        p.fps_history.value = 5;
        p.rot_opt.value = "lbfgs";
        p.use_prune.value = false;
        p.start_prune_at.value = 10;
        p.nprune_vals.value = 3;
        p.prune_threshold.value = 0.5;
        p.rotation_removal_projection_threshold.value =
            std::numeric_limits<double>::infinity();
        return p;
    }

    gpr::AtomsConfiguration makeConfig()
    {
        gpr::AtomsConfiguration cfg;
        gpr::Index_t n_atoms = 2;
        cfg.positions.resize(1, 3 * n_atoms);
        cfg.positions(0, 0) = 0.0;
        cfg.positions(0, 1) = 0.0;
        cfg.positions(0, 2) = 0.0;
        cfg.positions(0, 3) = 0.0;
        cfg.positions(0, 4) = 0.0;
        cfg.positions(0, 5) = 3.5;
        cfg.is_frozen.resize(1, n_atoms);
        cfg.is_frozen.setConstant(MOVING_ATOM);
        cfg.id.resize(1, n_atoms);
        cfg.id(0, 0) = 0;
        cfg.id(0, 1) = 1;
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

    struct DimerResult {
        Eigen::VectorXd R;
        double E;
        Eigen::VectorXd G;
        int force_calls;
        int gpr_calls;
    };

    DimerResult runDimer()
    {
#ifdef GPR_LINALG_SCALAPACK
        // Force MPI_Init early via DistributedState's idempotent initialiser.
        // The dimer HDF5 trace writer uses MPI_Initialized for rank gating,
        // and DistributedState owns the matching MPI_Finalize at process exit.
        gpr::linalg::DistributedState::instance().initialize();
#endif
        auto params = makeParams();
        auto atoms_config = makeConfig();

        pot::PotentialWrapper pot([]([[maybe_unused]] long N, const double* R,
                                     const int*, double* F, double* U, double*,
                                     const double*) {
            const double k = 1.0, r0 = 2.9;
            double dx = R[3] - R[0], dy = R[4] - R[1], dz = R[5] - R[2];
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < 1e-10) r = 1e-10;
            double dr = r - r0;
            if (U) *U = 0.5 * k * dr * dr;
            double f_mag = -k * dr / r;
            F[0] = f_mag * dx;
            F[1] = f_mag * dy;
            F[2] = f_mag * dz;
            F[3] = -F[0];
            F[4] = -F[1];
            F[5] = -F[2];
        });

        gpr::Observation init_mid;
        init_mid.R.resize(1, 6);
        init_mid.R.setZero();
        init_mid.R(0, 5) = 3.5;

        gpr::Observation init_obs;
        init_obs.clear();

        gpr::Coord orient(1, 6);
        orient.setZero();
        orient(0, 2) = -1.0;
        orient(0, 5) = 1.0;
        orient /= orient.norm();

        atmd::AtomicDimer dimer;
        dimer.setHdf5TracePath("gpr_optim_scalapack_mpi_test_out.h5");
        dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
        dimer.execute(pot);

        DimerResult res;
        res.force_calls = dimer.getTotalForceCalls();
        res.gpr_calls = dimer.getTotalGPRForceCalls();
        // Get final state from dimer's middle_point via a second short run
        // For now just check the call counts are deterministic
        return res;
    }
};

// All MPI ranks must produce the same force call count and GPR call count.
// This verifies the dimer takes the same algorithmic path regardless of nprocs.
TEST_F(ScalapackMPIConsistencyTest, DeterministicCallCounts)
{
    auto result = runDimer();

    // Force calls and GPR calls must be positive
    EXPECT_GE(result.force_calls, 2);
    EXPECT_GE(result.gpr_calls, 0);

#ifdef GPR_LINALG_SCALAPACK
    // Verify all ranks agree on call counts
    int global_force = 0, global_gpr = 0;
    MPI_Allreduce(&result.force_calls, &global_force, 1, MPI_INT, MPI_MAX,
                  MPI_COMM_WORLD);
    MPI_Allreduce(&result.gpr_calls, &global_gpr, 1, MPI_INT, MPI_MAX,
                  MPI_COMM_WORLD);
    EXPECT_EQ(result.force_calls, global_force)
        << "All ranks must make the same number of force calls";
    EXPECT_EQ(result.gpr_calls, global_gpr)
        << "All ranks must make the same number of GPR calls";
#endif
}

TEST_F(ScalapackMPIConsistencyTest,
       GeneralPotentialUsesEachImageRowAndCountsLogicalCalls)
{
#ifdef GPR_LINALG_SCALAPACK
    gpr::linalg::DistributedState::instance().initialize();
#endif

    aux::ProblemSetUp setup;
    auto atoms_config = makeConfig();
    gpr::vector3_reg cell[3] = {Eigen::Vector3d(10.0, 0.0, 0.0),
                                Eigen::Vector3d(0.0, 10.0, 0.0),
                                Eigen::Vector3d(0.0, 0.0, 10.0)};

    gpr::Observation obs;
    obs.R.resize(4, 6);
    obs.R.setZero();
    for (Eigen::Index row = 0; row < obs.R.rows(); ++row) {
        obs.R(row, 3) = static_cast<double>(row + 1);
        obs.R(row, 5) = static_cast<double>(row + 2);
    }

    int local_force_calls = 0;
    pot::PotentialWrapper pot(
        [&local_force_calls](long N, const double* R, const int*, double* F,
                             double* U, double*, const double*) {
            ++local_force_calls;
            const double marker = R[3] + 10.0 * R[5];
            if (U) *U = marker;
            for (long i = 0; i < 3 * N; ++i)
                F[i] = marker + static_cast<double>(i);
        });

    gpr::Index_t num_calls = 7;
    setup.calculateGeneralPotential(atoms_config, cell, obs, pot, num_calls);

    ASSERT_EQ(obs.E.rows(), 4);
    ASSERT_EQ(obs.G.rows(), 4);
    ASSERT_EQ(obs.G.cols(), 6);
    for (Eigen::Index row = 0; row < obs.R.rows(); ++row) {
        const double marker = obs.R(row, 3) + 10.0 * obs.R(row, 5);
        EXPECT_DOUBLE_EQ(obs.E(row, 0), marker);
        for (Eigen::Index col = 0; col < obs.G.cols(); ++col) {
            EXPECT_DOUBLE_EQ(obs.G(row, col),
                             -(marker + static_cast<double>(col)));
        }
    }
    EXPECT_EQ(num_calls, 11u);

#ifdef GPR_LINALG_SCALAPACK
    int total_force_calls = 0;
    MPI_Allreduce(&local_force_calls, &total_force_calls, 1, MPI_INT, MPI_SUM,
                  MPI_COMM_WORLD);
    EXPECT_EQ(total_force_calls, 4);

    gpr::Index_t min_calls = 0;
    gpr::Index_t max_calls = 0;
    MPI_Allreduce(&num_calls, &min_calls, 1, MPI_UINT32_T, MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(&num_calls, &max_calls, 1, MPI_UINT32_T, MPI_MAX,
                  MPI_COMM_WORLD);
    EXPECT_EQ(min_calls, 11u);
    EXPECT_EQ(max_calls, 11u);
#else
    EXPECT_EQ(local_force_calls, 4);
#endif
}

#ifdef GPR_LINALG_SCALAPACK
TEST_F(ScalapackMPIConsistencyTest,
       SmallOracleBatchesUseAvailableRanksWithoutDuplicateMeasurements)
{
    gpr::linalg::DistributedState::instance().initialize();
    int ranks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    aux::ProblemSetUp setup;
    auto atoms_config = makeConfig();
    gpr::vector3_reg cell[3] = {Eigen::Vector3d(10.0, 0.0, 0.0),
                                Eigen::Vector3d(0.0, 10.0, 0.0),
                                Eigen::Vector3d(0.0, 0.0, 10.0)};
    for (const int images: {1, 2, 3, 5}) {
        SCOPED_TRACE(images);
        gpr::Observation observation;
        observation.R.resize(images, 6);
        for (int row = 0; row < images; ++row)
            for (int column = 0; column < 6; ++column)
                observation.R(row, column) = row + (column + 1) / 8.0;
        int local_calls = 0;
        pot::PotentialWrapper potential(
            [&local_calls](long atoms, const double* positions, const int*,
                           double* forces, double* energy, double*,
                           const double*) {
                ++local_calls;
                *energy = 0.0;
                for (long i = 0; i < 3 * atoms; ++i) {
                    *energy += 0.5 * positions[i] * positions[i];
                    forces[i] = -positions[i];
                }
            });
        gpr::Index_t calls = 7;
        setup.calculateGeneralPotential(atoms_config, cell, observation,
                                        potential, calls);
        EXPECT_EQ(calls, 7u + images);
        EXPECT_LE(local_calls, (images + ranks - 1) / ranks);
        int measured_calls = 0;
        MPI_Allreduce(&local_calls, &measured_calls, 1, MPI_INT, MPI_SUM,
                      MPI_COMM_WORLD);
        EXPECT_EQ(measured_calls, images);
        ASSERT_EQ(observation.E.rows(), images);
        ASSERT_EQ(observation.G.rows(), images);
        ASSERT_EQ(observation.G.cols(), 6);
        for (int row = 0; row < images; ++row) {
            EXPECT_DOUBLE_EQ(observation.E(row, 0),
                             0.5 * observation.R.row(row).squaredNorm());
            for (int column = 0; column < 6; ++column)
                EXPECT_DOUBLE_EQ(observation.G(row, column),
                                 observation.R(row, column));
        }
    }
}

TEST_F(ScalapackMPIConsistencyTest, GpOieSingleImageOracleIsDistributed)
{
    gpr::linalg::DistributedState::instance().initialize();

    int local_oracle_calls = 0;
    auto oracle =
        [&local_oracle_calls](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        ++local_oracle_calls;
        const double energy = 0.5 * x.squaredNorm();
        return {energy, x};
    };

    gpr::neb::GPNEBConfig cfg;
    cfg.mode = gpr::neb::NEBMode::GP_OIE;
    cfg.max_outer_iter = 1;
    cfg.max_inner_iter_gp = 1;
    cfg.inner_conv_tol = -1.0;
    cfg.conv_tol = -1.0;
    cfg.inner_step_size = 0.0;
    cfg.evals_per_iter = 1;
    cfg.acquisition = gpr::neb::AcquisitionType::MaxForce;
    cfg.climbing_image = false;
    cfg.verbose = false;
    cfg.n_atoms = 2;
    cfg.gp_setup = [this](gpr::InputParameters& params,
                          gpr::AtomsConfiguration& atoms_config) {
        params = makeParams();
        params.max_iter.value = 1;
        params.scalapack_block_size.value = 4;
        atoms_config = makeConfig();
    };

    Eigen::VectorXd initial(6), final_state(6);
    initial << 0.0, 0.0, 0.0, 0.0, 0.0, 3.0;
    final_state << 0.0, 0.0, 0.0, 0.2, 0.0, 3.2;

    auto result = gpr::neb::gpNEB(oracle, initial, final_state, 1, cfg);
    // GPNEBResult owns the path through a unique_ptr, so the ledger entry below
    // has to take it by move; keep the count the later expectations read.
    const int result_oracle_calls = result.oracle_calls;

    const int global_oracle_calls =
        gpr::neb::reduceOracleProviderCalls(local_oracle_calls);

    EXPECT_EQ(result_oracle_calls, 2 + cfg.evals_per_iter);
    EXPECT_EQ(global_oracle_calls, result_oracle_calls);

    gpr::neb::OCINEBResult attempt;
    attempt.neb_result = std::move(result);
    gpr::neb::OCINEBOracleCallLedger ledger;
    ledger.record(attempt);
    const auto summary = ledger.reconcile(global_oracle_calls);
    EXPECT_EQ(summary.total, result_oracle_calls);
    EXPECT_EQ(summary.transition, 0);

    int nprocs = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    if (nprocs > 1 && local_oracle_calls < result_oracle_calls) {
        EXPECT_THROW((void)ledger.reconcile(local_oracle_calls),
                     std::logic_error);
    }
}
#endif

// The ScaLAPACK backend must produce identical results to the Eigen backend
// for nprocs=1 (within floating-point tolerance from different BLAS impl).
// Reference values from the Eigen backend.
TEST_F(ScalapackMPIConsistencyTest, BackendUnitTests)
{
    // Test the 7 linalg functions on a GP-realistic matrix (7x7 block)
    // to catch any numerical divergence between backends.
    const int n = 7;
    gpr::EigenMatrix C(n, n);
    // SPD matrix mimicking a GP covariance block (diagonal-dominant)
    C.setZero();
    for (int i = 0; i < n; ++i) {
        C(i, i) = 10.0 + i;
        for (int j = i + 1; j < n; ++j) {
            double v = 1.0 / (1.0 + std::abs(i - j));
            C(i, j) = v;
            C(j, i) = v;
        }
    }

    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));

#ifdef GPR_LINALG_SCALAPACK
    const bool root_has_dense =
        gpr::linalg::DistributedState::instance().is_root();
    gpr::EigenMatrix L_dense = gpr::linalg::DistributedState::instance().gather(
        gpr::linalg::DistributedState::instance().cached_L(),
        gpr::linalg::DistributedState::instance().cached_L_desc(),
        gpr::linalg::DistributedState::instance().cached_n(),
        gpr::linalg::DistributedState::instance().cached_n(), false);
    if (L_dense.size() != 0) {
        for (int j = 1; j < L_dense.cols(); ++j)
            for (int i = 0; i < j; ++i)
                L_dense(i, j) = 0.0;
    }
#else
    const bool root_has_dense = true;
    gpr::EigenMatrix& L_dense = L;
#endif

    if (root_has_dense) {
        gpr::EigenMatrix LLT = L_dense * L_dense.transpose();
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                EXPECT_NEAR(LLT(i, j), C(i, j), 1e-10);
    } else {
        EXPECT_EQ(L.size(), 0);
    }

    // Verify forward_solve: L * x = b => x = L^{-1} b
    Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(n, 1.0, 7.0);
    Eigen::VectorXd x = gpr::linalg::forward_solve(L, b);
    if (root_has_dense) {
        Eigen::VectorXd Lx = L_dense * x;
        for (int i = 0; i < n; ++i)
            EXPECT_NEAR(Lx(i), b(i), 1e-10);
    } else {
        EXPECT_EQ(L.size(), 0);
    }

    // Verify back_solve: L^T * x = b
    x = gpr::linalg::back_solve(L, b);
    if (root_has_dense) {
        Eigen::VectorXd LTx = L_dense.transpose() * x;
        for (int i = 0; i < n; ++i)
            EXPECT_NEAR(LTx(i), b(i), 1e-10);
    } else {
        EXPECT_EQ(L.size(), 0);
    }

    // Verify cholesky_inverse: Cinv * C = I
    gpr::EigenMatrix Cinv = gpr::linalg::cholesky_inverse(L);
    gpr::EigenMatrix I = Cinv * C;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            EXPECT_NEAR(I(i, j), (i == j) ? 1.0 : 0.0, 1e-10);

    // Verify log_det_cholesky
    double ld = gpr::linalg::log_det_cholesky(L);
    double ld_ref = 0.0;
    if (root_has_dense) {
        for (int i = 0; i < n; ++i)
            ld_ref += std::log(L_dense(i, i));
    }
#ifdef GPR_LINALG_SCALAPACK
    MPI_Bcast(&ld_ref, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
#endif
    EXPECT_NEAR(ld, ld_ref, 1e-12);

#ifdef GPR_LINALG_SCALAPACK
    // Verify all ranks agree on log-det
    double ld_max = 0.0;
    MPI_Allreduce(&ld, &ld_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    EXPECT_NEAR(ld, ld_max, 1e-12) << "All ranks must compute the same log-det";
#endif
}

// Bitwise parity contract of the distributed training-covariance
// assembly: the one-owner-per-block partials reduced via
// disjoint_sum_bcast, followed by rank-local constant-block and noise
// adds, must reproduce the serial_per_rank (every-rank-full) assembly
// bit-for-bit. Any block-ownership overlap or reduction rounding
// divergence breaks exact equality.
TEST(DisjointCovarianceReductionTest, DistributedMatchesSerialBitwise)
{
#ifdef GPR_LINALG_SCALAPACK
    gpr::linalg::DistributedState::instance().initialize();
#endif

    gpr::GaussianProcessRegression model;
    gpr::AtomsConfiguration conf_info;
    gpr::io::FileManager io_manager;

    gpr::EigenMatrix x1(14, 6);
    Eigen::VectorXd x1_ind(14);
    {
        gpr::FieldMatrixd tmp_vec(14, 7);
        io_manager.readFromPlainFile("tests/reference/gpr/ml/InputX1.dat",
                                     tmp_vec);
        gpr::EigenMatrix tmp_matrix = tmp_vec;
        x1 = tmp_matrix.block(0, 0, 14, 6);
        x1_ind = tmp_matrix.col(6);
    }

    conf_info.atoms_froz_active.positions.resize(1, 26 * 3);
    conf_info.atoms_froz_active.type.resize(1, 26);
    conf_info.atoms_mov.type.resize(1, 2);
    conf_info.pairtype.resize(2, 2);
    io_manager.readFromPlainFile(
        "tests/reference/gpr/ml/ConfigurationFrozen.dat",
        conf_info.atoms_froz_active.positions);
    conf_info.atoms_mov.type.setConstant(0);
    conf_info.atoms_froz_active.type.setConstant(1);
    conf_info.pairtype(0, 0) = 0;
    conf_info.pairtype(0, 1) = 1;
    conf_info.pairtype(1, 0) = 1;
    conf_info.pairtype(1, 1) = EMPTY;
    conf_info.n_pt = 2;

    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.;
    model.setParameters(gpr_parameters);

    auto& sexpat = model.getSexpAtCovarianceFunction();
    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setMagnSigma2(6.93874748072254e-009);
    sexpat.setLengthScale(888.953211438594e-006);
    sexpat.setConfInfo(conf_info);
    model.getConstantCovarianceFunction().setConstSigma2(1.);
    model.getLikGaussian().setSigma2(10.0000000000000e-009);

    gpr::EigenMatrix K_dist, K_serial;
    model.evaluateTrainingCovarianceMatrix(x1, x1_ind, K_dist,
                                           /*serial_per_rank=*/false);
    model.evaluateTrainingCovarianceMatrix(x1, x1_ind, K_serial,
                                           /*serial_per_rank=*/true);

    ASSERT_EQ(K_dist.rows(), K_serial.rows());
    ASSERT_EQ(K_dist.cols(), K_serial.cols());
    EXPECT_EQ(0, std::memcmp(K_dist.data(), K_serial.data(),
                             sizeof(double) * K_dist.size()))
        << "Distributed training-cov assembly must equal the serial "
           "assembly bit-for-bit";

    // Same contract for the geometry-cached assembly path.
    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(model.prepareTrainingKernelGeometry(x1, x1_ind, geom));

    gpr::EigenMatrix Kg_dist, Kg_serial;
    ASSERT_TRUE(model.evaluateTrainingCovarianceMatrixFromGeometry(
        geom, x1, x1_ind, Kg_dist, /*serial_per_rank=*/false));
    ASSERT_TRUE(model.evaluateTrainingCovarianceMatrixFromGeometry(
        geom, x1, x1_ind, Kg_serial, /*serial_per_rank=*/true));

    ASSERT_EQ(Kg_dist.rows(), Kg_serial.rows());
    ASSERT_EQ(Kg_dist.cols(), Kg_serial.cols());
    EXPECT_EQ(0, std::memcmp(Kg_dist.data(), Kg_serial.data(),
                             sizeof(double) * Kg_dist.size()))
        << "Geometry-cached distributed assembly must equal the serial "
           "assembly bit-for-bit";

#ifdef GPR_LINALG_SCALAPACK
    // Cross-rank agreement: every rank holds the identical reduced K.
    gpr::EigenMatrix K_max = K_dist;
    MPI_Allreduce(MPI_IN_PLACE, K_max.data(), static_cast<int>(K_max.size()),
                  MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    EXPECT_EQ(0, std::memcmp(K_dist.data(), K_max.data(),
                             sizeof(double) * K_dist.size()))
        << "All ranks must hold the identical training covariance";
#endif
}

#ifdef GPR_LINALG_SCALAPACK
class DistributedObjectiveModel : public gpr::GaussianProcessRegression {
public:
    using gpr::GaussianProcessRegression::backend;
    using gpr::GaussianProcessRegression::permuteTrainingVector;
};

#ifdef USE_RGMIN
std::uint64_t acceptedPathHash(const std::vector<Eigen::VectorXd>& path)
{
    std::uint64_t hash = UINT64_C(14695981039346656037);
    const auto add_bytes = [&](const void* data, std::size_t bytes) {
        const auto* octets = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < bytes; ++i) {
            hash ^= octets[i];
            hash *= UINT64_C(1099511628211);
        }
    };
    const std::uint64_t steps = path.size();
    add_bytes(&steps, sizeof(steps));
    for (const auto& point: path) {
        const std::uint64_t dimensions =
            static_cast<std::uint64_t>(point.size());
        add_bytes(&dimensions, sizeof(dimensions));
        add_bytes(point.data(),
                  static_cast<std::size_t>(point.size()) * sizeof(double));
    }
    return hash;
}
#endif

class DistributedObjectiveTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        gpr::io::FileManager files;
        gpr::FieldMatrixd input(14, 7);
        files.readFromPlainFile("tests/reference/gpr/ml/InputX1.dat", input);
        const gpr::EigenMatrix rows = input;
        x = rows.leftCols(6);
        indices = rows.col(6);
        targets = Eigen::VectorXd::LinSpaced(14, -0.2, 0.3);

        configuration.atoms_froz_active.positions.resize(1, 26 * 3);
        configuration.atoms_froz_active.type.resize(1, 26);
        configuration.atoms_mov.type.resize(1, 2);
        configuration.pairtype.resize(2, 2);
        files.readFromPlainFile(
            "tests/reference/gpr/ml/ConfigurationFrozen.dat",
            configuration.atoms_froz_active.positions);
        configuration.atoms_mov.type.setConstant(0);
        configuration.atoms_froz_active.type.setConstant(1);
        configuration.pairtype << 0, 1, 1, EMPTY;
        configuration.n_pt = 2;

        gpr::GPRSetup parameters;
        parameters.jitter_sigma2 = 3e-5;
        model.setParameters(parameters);
        model.setKappaMax(1e5);
        auto& kernel = model.getSexpAtCovarianceFunction();
        kernel.getLengthScaleRef().resize(1, 2);
        kernel.getLengthScaleRef() << 0.6, 0.9;
        kernel.setMagnSigma2(1.25);
        kernel.setConfInfo(configuration);
        model.getLikGaussian().setSigma2(0.02);
        ASSERT_TRUE(model.prepareTrainingKernelGeometry(x, indices, geometry));
        ASSERT_TRUE(geometry.pair_local.valid);
        theta = kernel.combineParameters();
    }

    double denseObjective(const Eigen::VectorXd& parameters)
    {
        model.setParameters(parameters);
        gpr::EigenMatrix covariance;
        if (!model.evaluateTrainingCovarianceMatrixFromGeometry(
                geometry, x, indices, covariance, true))
            return std::numeric_limits<double>::quiet_NaN();
        covariance.diagonal().array() += model.getJitterSigma2();
        Eigen::LLT<gpr::EigenMatrix> factor(covariance);
        if (factor.info() != Eigen::Success)
            return std::numeric_limits<double>::quiet_NaN();
        const gpr::EigenMatrix lower = factor.matrixL();
        const Eigen::VectorXd transformed = factor.matrixL().solve(targets);
        return 0.5 * x.rows() * std::log(2.0 * M_PI) +
               lower.diagonal().array().log().sum() +
               0.5 * transformed.squaredNorm() -
               model.getConstantCovarianceFunction().calculateLogPrior() -
               model.getSexpAtCovarianceFunction().calculateLogPrior() -
               model.getLikGaussian().evaluateLogPrior();
    }

    DistributedObjectiveModel model;
    gpr::AtomsConfiguration configuration;
    gpr::EigenMatrix x;
    Eigen::VectorXd indices, targets, theta;
    gpr::TrainingKernelGeometry geometry;
};

TEST_F(DistributedObjectiveTest, OwnedAssemblyMatchesFreshDenseFactor)
{
    for (bool hssvd: {true, false}) {
        model.setHssvdBackend(hssvd);
        for (int block_size: {0, 4}) {
            model.backend().distributed().configure(block_size, 0);
            SCOPED_TRACE(::testing::Message()
                         << "hssvd=" << hssvd << " block_size=" << block_size);
            for (bool nugget: {false, true}) {
                model.setPrincipledNugget(nugget);
                for (double constant: {0.0, 0.4}) {
                    SCOPED_TRACE(::testing::Message()
                                 << "nugget=" << nugget
                                 << " constant=" << constant);
                    model.getConstantCovarianceFunction().setConstSigma2(
                        constant);
                    const auto assemblies =
                        model
                            .distributedTrainingCovarianceAssemblyCallsForTesting();
                    const double actual = model.evaluateEnergyFromGeometry(
                        theta, geometry, x, indices, targets);
                    ASSERT_TRUE(std::isfinite(actual));
                    if (!hssvd)
                        EXPECT_EQ(
                            model
                                .distributedTrainingCovarianceAssemblyCallsForTesting(),
                            assemblies + 1);
                    auto& state = model.backend().distributed();
                    ASSERT_TRUE(state.cached_L_owned_by(&model));
                    const int n = static_cast<int>(x.rows());
                    const gpr::EigenMatrix owned_factor = state.gather(
                        state.cached_L(), state.cached_L_desc(), n, n);

                    gpr::EigenMatrix covariance;
                    ASSERT_TRUE(
                        model.evaluateTrainingCovarianceMatrixFromGeometry(
                            geometry, x, indices, covariance, true, false));
                    covariance =
                        model.symmetricMatrixInTrainingFactorLayout(covariance);
                    covariance.diagonal().array() += model.getJitterSigma2();
                    Eigen::VectorXd update = Eigen::VectorXd::Zero(n);
                    for (int i = 0; i < n; ++i)
                        if (indices(i) == 0.0) update(i) = std::sqrt(constant);
                    update = model.permuteTrainingVector(update);
                    gpr::EigenMatrix lower;
                    ASSERT_TRUE(model.backend().cholesky(covariance, lower));
                    ASSERT_TRUE(
                        model.backend().cholesky_rank_update(lower, update));
                    const gpr::EigenMatrix dense_factor = state.gather(
                        state.cached_L(), state.cached_L_desc(), n, n);
                    for (int column = 0; column < n; ++column)
                        for (int row = column; row < n; ++row)
                            EXPECT_EQ(0, std::memcmp(&owned_factor(row, column),
                                                     &dense_factor(row, column),
                                                     sizeof(double)))
                                << row << ", " << column;
                    const Eigen::VectorXd transformed =
                        model.backend().forward_solve(
                            lower, model.permuteTrainingVector(targets));
                    const double expected =
                        0.5 * n * std::log(2.0 * M_PI) +
                        model.backend().log_det_cholesky(lower) +
                        0.5 * transformed.dot(transformed) -
                        model.getConstantCovarianceFunction()
                            .calculateLogPrior() -
                        model.getSexpAtCovarianceFunction()
                            .calculateLogPrior() -
                        model.getLikGaussian().evaluateLogPrior();
                    EXPECT_DOUBLE_EQ(actual, expected);
                }
            }
        }
    }
}

TEST_F(DistributedObjectiveTest, ObjectiveGradientMatchesDenseDifferences)
{
    for (bool hssvd: {true, false}) {
        model.setHssvdBackend(hssvd);
        for (int block_size: {0, 4}) {
            model.backend().distributed().configure(block_size, 0);
            SCOPED_TRACE(::testing::Message()
                         << "hssvd=" << hssvd << " block_size=" << block_size);
            model.getConstantCovarianceFunction().setConstSigma2(0.4);
            for (bool nugget: {false, true}) {
                SCOPED_TRACE(nugget);
                model.setPrincipledNugget(nugget);
                double objective = 0.0;
                Eigen::VectorXd gradient;
                gpr::EnergyAndGradient result(objective, gradient);
                model.evaluateEnergyAndGradientFromGeometry(
                    theta, geometry, x, indices, targets, result);
                ASSERT_EQ(gradient.size(), theta.size());
                EXPECT_NEAR(objective, denseObjective(theta), 1e-10);
                constexpr double step = 1e-5;
                for (Eigen::Index parameter = 0; parameter < theta.size();
                     ++parameter) {
                    Eigen::VectorXd plus = theta, minus = theta;
                    plus(parameter) += step;
                    minus(parameter) -= step;
                    const double derivative =
                        (denseObjective(plus) - denseObjective(minus)) /
                        (2.0 * step);
                    ASSERT_TRUE(std::isfinite(derivative));
                    EXPECT_NEAR(gradient(parameter), derivative,
                                5e-6 * std::max(1.0, std::abs(derivative)))
                        << parameter;
                }
            }
        }
    }
}

TEST_F(DistributedObjectiveTest,
       ExactHessianIsRankConsistentAndMatchesGradientDifferences)
{
    model.setHssvdBackend(false);
    model.backend().distributed().configure(4, 0);
    double objective = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient result(objective, gradient);
    model.evaluateEnergyAndGradientFromGeometry(theta, geometry, x, indices,
                                                targets, result);
    ASSERT_TRUE(std::isfinite(objective));

    Eigen::MatrixXd hessian;
    ASSERT_TRUE(model.assembleExactHessianLocalDense(
        indices, x, targets, static_cast<int>(theta.size()), hessian));
    ASSERT_TRUE(hessian.allFinite());
    for (const int threads: {1, 2, 4}) {
        Eigen::setNbThreads(threads);
        Eigen::MatrixXd repeated;
        ASSERT_TRUE(model.assembleExactHessianLocalDense(
            indices, x, targets, static_cast<int>(theta.size()), repeated));
        EXPECT_EQ(0, std::memcmp(hessian.data(), repeated.data(),
                                 sizeof(double) * hessian.size()))
            << "threads=" << threads;
    }
    Eigen::setNbThreads(1);
    Eigen::MatrixXd rank_zero = hessian;
    MPI_Bcast(rank_zero.data(), static_cast<int>(rank_zero.size()), MPI_DOUBLE,
              0, MPI_COMM_WORLD);
    EXPECT_EQ(0, std::memcmp(rank_zero.data(), hessian.data(),
                             sizeof(double) * hessian.size()));
    std::uint64_t hessian_hash = UINT64_C(14695981039346656037);
    const auto* bytes = reinterpret_cast<const unsigned char*>(hessian.data());
    for (std::size_t i = 0;
         i < static_cast<std::size_t>(hessian.size()) * sizeof(double); ++i) {
        hessian_hash ^= bytes[i];
        hessian_hash *= UINT64_C(1099511628211);
    }
    std::uint64_t minimum_hash = 0, maximum_hash = 0;
    MPI_Allreduce(&hessian_hash, &minimum_hash, 1, MPI_UINT64_T, MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(&hessian_hash, &maximum_hash, 1, MPI_UINT64_T, MPI_MAX,
                  MPI_COMM_WORLD);
    EXPECT_EQ(minimum_hash, maximum_hash);
    if (model.mpiContext().rank == 0)
        std::printf("EXACT_HESSIAN_HASH=%016llx\n",
                    static_cast<unsigned long long>(hessian_hash));

    constexpr double step = 1.0e-5;
    for (Eigen::Index column = 0; column < theta.size(); ++column) {
        auto gradient_at = [&](Eigen::VectorXd point) {
            double energy = 0.0;
            Eigen::VectorXd value;
            gpr::EnergyAndGradient evaluated(energy, value);
            model.evaluateEnergyAndGradientFromGeometry(
                point, geometry, x, indices, targets, evaluated);
            return value;
        };
        Eigen::VectorXd plus = theta, minus = theta;
        plus(column) += step;
        minus(column) -= step;
        const Eigen::VectorXd numeric =
            (gradient_at(plus) - gradient_at(minus)) / (2.0 * step);
        const double scale = std::max(1.0, numeric.cwiseAbs().maxCoeff());
        EXPECT_LE((hessian.col(column) - numeric).cwiseAbs().maxCoeff(),
                  2.0e-3 * scale)
            << column;
    }
}

TEST_F(DistributedObjectiveTest,
       LocalDenseExactHessianRejectsDifferentObjectiveBackends)
{
    Eigen::MatrixXd hessian;
    model.setHyperparameterObjectiveMode(gpr::HyperparameterObjectiveMode::LOO);
    EXPECT_FALSE(model.assembleExactHessianLocalDense(
        indices, x, targets, static_cast<int>(theta.size()), hessian));
    model.setHyperparameterObjectiveMode(
        gpr::HyperparameterObjectiveMode::LOCAL_LOO);
    EXPECT_FALSE(model.assembleExactHessianLocalDense(
        indices, x, targets, static_cast<int>(theta.size()), hessian));
    model.setHyperparameterObjectiveMode(
        gpr::HyperparameterObjectiveMode::NLML);
    model.setHssvdBackend(true);
    EXPECT_FALSE(model.assembleExactHessianLocalDense(
        indices, x, targets, static_cast<int>(theta.size()), hessian));
}

#ifdef USE_RGMIN
TEST_F(DistributedObjectiveTest, ExactRfoAcceptedPathIsBitIdentical)
{
    gpr::Observation observation;
    observation.R = x.topRows(2);
    observation.E.resize(1, 2);
    observation.G.resize(2, 6);
    for (Eigen::Index row = 0; row < 2; ++row) {
        observation.E(0, row) = targets(row);
        for (Eigen::Index dimension = 0; dimension < 6; ++dimension)
            observation.G(row, dimension) = targets(2 + 2 * dimension + row);
    }
    model.setHssvdBackend(false);
    model.backend().distributed().configure(4, 0);
    model.setHyperparameterOptimizationMode(
        gpr::HyperparameterOptimizationMode::RGMIN_OPT);
    model.setRgminMethod(RGMIN_RFO);
    model.setOptimizationSubsetHistory(0);
    model.optimize(observation);
    ASSERT_FALSE(model.failedOptim());

    const auto& path = model.rgminAcceptedPathForTesting();
    ASSERT_GT(path.size(), 1u);
    const std::uint64_t hash = acceptedPathHash(path);
    const std::uint64_t steps = path.size();
    std::uint64_t minimum = 0, maximum = 0;
    MPI_Allreduce(&hash, &minimum, 1, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&hash, &maximum, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
    EXPECT_EQ(minimum, maximum);
    // ab0fb64e measured 9 steps and 0x055f02fbb34052bb on this ScaLAPACK
    // build, with np=1 and np=2 bit-identical. The two training rows lie
    // inside one length scale, so the fit holds the length scales and moves
    // only the amplitude. e7cba11f2 removes those inactive rows from the
    // exact Hessian before RFO, and the accepted path is then 8 steps.
    // develop 4b14f88b moves that free magnitude by a few units in the last
    // place. The ranks stay bit-identical.
    EXPECT_EQ(steps, 8u);
    EXPECT_EQ(hash, UINT64_C(0x90766e79c5cac388));
    if (model.mpiContext().rank == 0)
        std::printf("RGMIN_TRAJECTORY_HASH=%016llx STEPS=%llu\n",
                    static_cast<unsigned long long>(hash),
                    static_cast<unsigned long long>(steps));
}

TEST_F(DistributedObjectiveTest,
       ConcreteModelOptimizeDispatchesExactRfoThroughProductionWrapper)
{
    for (const char* spelling: {"RGMIN_RFO", "rfo", "newton"}) {
        SCOPED_TRACE(spelling);
        gpr::GaussianProcessRegression concrete;
        gpr::GPRSetup parameters;
        parameters.jitter_sigma2 = 3e-5;
        concrete.setParameters(parameters);
        concrete.setKappaMax(1e5);
        auto& kernel = concrete.getSexpAtCovarianceFunction();
        kernel.getLengthScaleRef().resize(1, 2);
        kernel.getLengthScaleRef() << 0.6, 0.9;
        kernel.setMagnSigma2(1.25);
        kernel.setConfInfo(configuration);
        concrete.getLikGaussian().setSigma2(0.02);

        gpr::Observation observation;
        observation.R = x.topRows(2);
        observation.E.resize(1, 2);
        observation.G.resize(2, 6);
        for (Eigen::Index row = 0; row < 2; ++row) {
            observation.E(0, row) = targets(row);
            for (Eigen::Index dimension = 0; dimension < 6; ++dimension)
                observation.G(row, dimension) =
                    targets(2 + 2 * dimension + row);
        }
        concrete.setHssvdBackend(false);
        concrete.setScalapackBlockSize(4);
        concrete.setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::RGMIN_OPT);
        rgmin_method_t method = RGMIN_RFO;
        if (std::strcmp(spelling, "RGMIN_RFO") != 0) {
            ASSERT_TRUE(funcmin::RgminOpt::methodFromName(spelling, method));
        }
        ASSERT_EQ(method, RGMIN_RFO);
        concrete.setRgminMethod(method);
        concrete.setOptimizationSubsetHistory(0);
        concrete.optimize(observation);

        EXPECT_FALSE(concrete.failedOptim());
        EXPECT_EQ(concrete.rgminNewtonRouteForTesting(),
                  static_cast<int>(funcmin::RgminOpt::NewtonRoute::Completed));
        const auto& path = concrete.rgminAcceptedPathForTesting();
        EXPECT_EQ(path.size(), 8u);
        EXPECT_EQ(concrete.lastFitIterations(), 7);
        EXPECT_EQ(concrete.lastFitEvaluationsForTesting(), 8u);
        const std::uint64_t hash = acceptedPathHash(path);
        std::uint64_t minimum = 0, maximum = 0;
        MPI_Allreduce(&hash, &minimum, 1, MPI_UINT64_T, MPI_MIN,
                      MPI_COMM_WORLD);
        MPI_Allreduce(&hash, &maximum, 1, MPI_UINT64_T, MPI_MAX,
                      MPI_COMM_WORLD);
        EXPECT_EQ(minimum, maximum);
        if (std::strcmp(spelling, "RGMIN_RFO") == 0) {
            EXPECT_EQ(hash, UINT64_C(0xa4d5742d3d9f141e));
        }
        if (concrete.mpiContext().rank == 0 &&
            std::strcmp(spelling, "RGMIN_RFO") == 0)
            std::printf("CONCRETE_RGMIN_TRAJECTORY_HASH=%016llx STEPS=%llu\n",
                        static_cast<unsigned long long>(hash),
                        static_cast<unsigned long long>(path.size()));
    }
}

gpr::Observation twoPointObservation(const gpr::EigenMatrix& rows,
                                     const Eigen::VectorXd& values)
{
    gpr::Observation observation;
    observation.R = rows.topRows(2);
    observation.E.resize(1, 2);
    observation.G.resize(2, 6);
    for (Eigen::Index row = 0; row < 2; ++row) {
        observation.E(0, row) = values(row);
        for (Eigen::Index dimension = 0; dimension < 6; ++dimension)
            observation.G(row, dimension) = values(2 + 2 * dimension + row);
    }
    return observation;
}

void expectIdenticalParameters(const Eigen::VectorXd& parameters)
{
    Eigen::VectorXd lowest = parameters;
    Eigen::VectorXd highest = parameters;
    MPI_Allreduce(MPI_IN_PLACE, lowest.data(), static_cast<int>(lowest.size()),
                  MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, highest.data(),
                  static_cast<int>(highest.size()), MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
    EXPECT_EQ(0, std::memcmp(
                     lowest.data(), highest.data(),
                     sizeof(double) * static_cast<std::size_t>(lowest.size())));
}

void prepareConcreteTwoPoint(gpr::GaussianProcessRegression& concrete,
                             const gpr::AtomsConfiguration& configuration)
{
    gpr::GPRSetup parameters;
    parameters.jitter_sigma2 = 3e-5;
    concrete.setParameters(parameters);
    concrete.setKappaMax(1e5);
    auto& kernel = concrete.getSexpAtCovarianceFunction();
    kernel.getLengthScaleRef().resize(1, 2);
    kernel.getLengthScaleRef() << 0.6, 0.9;
    kernel.setMagnSigma2(1.25);
    kernel.setConfInfo(configuration);
    concrete.getLikGaussian().setSigma2(0.02);
    concrete.setScalapackBlockSize(4);
    concrete.setHyperparameterOptimizationMode(
        gpr::HyperparameterOptimizationMode::RGMIN_OPT);
    concrete.setRgminMethod(RGMIN_RFO);
    concrete.setOptimizationSubsetHistory(0);
}

TEST_F(DistributedObjectiveTest, ExactRfoHssvdPublishesOneParameterVector)
{
    const gpr::Observation observation = twoPointObservation(x, targets);
    gpr::GaussianProcessRegression concrete;
    prepareConcreteTwoPoint(concrete, configuration);
    concrete.setHssvdBackend(true);
    const Eigen::VectorXd before = concrete.fittedKernelParameters();
    concrete.optimize(observation);
    const Eigen::VectorXd after = concrete.fittedKernelParameters();
    const int route = concrete.rgminNewtonRouteForTesting();
    const int failed = concrete.failedOptim() ? 1 : 0;
    if (concrete.mpiContext().rank == 0)
        std::printf("HSSVD_EXACT_RFO route=%d failed=%d nprocs=%d\n", route,
                    failed, concrete.mpiContext().nprocs);
    int route_min = 0, route_max = 0, failed_min = 0, failed_max = 0;
    MPI_Allreduce(&route, &route_min, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&route, &route_max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&failed, &failed_min, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&failed, &failed_max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    EXPECT_EQ(route_min, route_max);
    EXPECT_EQ(failed_min, failed_max);
    expectIdenticalParameters(after);
    const bool refused =
        route == static_cast<int>(
                     funcmin::RgminOpt::NewtonRoute::UnavailableHessian) ||
        route ==
            static_cast<int>(funcmin::RgminOpt::NewtonRoute::SolverFailure);
    EXPECT_FALSE(concrete.failedOptim());
    EXPECT_EQ(route,
              static_cast<int>(funcmin::RgminOpt::NewtonRoute::Completed));
    if (refused) {
        EXPECT_EQ(failed, 1);
        ASSERT_EQ(after.size(), before.size());
        EXPECT_EQ(0, std::memcmp(after.data(), before.data(),
                                 sizeof(double) *
                                     static_cast<std::size_t>(before.size())))
            << "a refused exact Hessian left a rank-local theta";
    }
}

TEST_F(DistributedObjectiveTest, ExactRfoThenLbfgsMatchesFreshLbfgs)
{
    const gpr::Observation observation = twoPointObservation(x, targets);
    const auto same_point = [](const Eigen::VectorXd& left,
                               const Eigen::VectorXd& right) {
        ASSERT_EQ(left.size(), right.size());
        EXPECT_EQ(0, std::memcmp(left.data(), right.data(),
                                 sizeof(double) *
                                     static_cast<std::size_t>(left.size())));
    };
    for (const bool hssvd: {true, false}) {
        SCOPED_TRACE(hssvd);
        gpr::GaussianProcessRegression sequenced;
        prepareConcreteTwoPoint(sequenced, configuration);
        sequenced.setHssvdBackend(hssvd);
        sequenced.setRgminWarmStart(false);
        sequenced.optimize(observation);
        EXPECT_FALSE(sequenced.failedOptim());
        EXPECT_EQ(sequenced.rgminNewtonRouteForTesting(),
                  static_cast<int>(funcmin::RgminOpt::NewtonRoute::Completed));
        const Eigen::VectorXd start = sequenced.fittedKernelParameters();
        sequenced.setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::MAP_LBFGS);
        const Eigen::Index lengths =
            sequenced.getSexpAtCovarianceFunction().getLengthScaleRef().size();
        const bool fit_noise = sequenced.getLikGaussian().getOptimizeSigma2();
        std::vector<bool> amplitude_only(
            static_cast<std::size_t>(1 + lengths) + (fit_noise ? 1u : 0u),
            true);
        std::fill(
            amplitude_only.begin() + 1,
            amplitude_only.begin() + static_cast<std::size_t>(1 + lengths),
            false);
        sequenced.setHyperparameterActiveMaskForTesting(amplitude_only);
        sequenced.getSexpAtCovarianceFunction().setParameters(start);
        sequenced.forgetRgminSessions();
        gpr::g_max_cond_k = 0.0;
        sequenced.optimize(observation);
        const double sequenced_cond = gpr::g_max_cond_k;
        const Eigen::VectorXd sequenced_theta =
            sequenced.fittedKernelParameters();
        const std::vector<Eigen::VectorXd> sequenced_path =
            sequenced.rgminAcceptedPathForTesting();
        const bool sequenced_cholesky =
            sequenced.hssvdObjectiveTraceViaCholeskyForTesting();

        gpr::GaussianProcessRegression fresh;
        prepareConcreteTwoPoint(fresh, configuration);
        fresh.setHssvdBackend(hssvd);
        fresh.setRgminWarmStart(false);
        fresh.setRgminMethod(RGMIN_LBFGS);
        fresh.setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::MAP_LBFGS);
        fresh.getSexpAtCovarianceFunction().setParameters(start);
        gpr::g_max_cond_k = 0.0;
        fresh.optimize(observation);
        EXPECT_EQ(gpr::g_max_cond_k, sequenced_cond);
        EXPECT_EQ(fresh.hssvdObjectiveTraceViaCholeskyForTesting(),
                  sequenced_cholesky);
        same_point(sequenced_theta, fresh.fittedKernelParameters());
        expectIdenticalParameters(sequenced_theta);
        expectIdenticalParameters(fresh.fittedKernelParameters());
        const auto& fresh_path = fresh.rgminAcceptedPathForTesting();
        ASSERT_EQ(sequenced_path.size(), fresh_path.size());
        for (std::size_t step = 0; step < fresh_path.size(); ++step)
            same_point(sequenced_path[step], fresh_path[step]);
        const std::uint64_t hash = acceptedPathHash(sequenced_path);
        std::uint64_t minimum = 0, maximum = 0;
        MPI_Allreduce(&hash, &minimum, 1, MPI_UINT64_T, MPI_MIN,
                      MPI_COMM_WORLD);
        MPI_Allreduce(&hash, &maximum, 1, MPI_UINT64_T, MPI_MAX,
                      MPI_COMM_WORLD);
        EXPECT_EQ(minimum, maximum);
    }
}

TEST_F(DistributedObjectiveTest, ExactRfoLooRefusesWithoutChangingParameters)
{
    const gpr::Observation observation = twoPointObservation(x, targets);
    gpr::GaussianProcessRegression concrete;
    prepareConcreteTwoPoint(concrete, configuration);
    concrete.setHyperparameterObjectiveMode(
        gpr::HyperparameterObjectiveMode::LOO);
    const Eigen::VectorXd before = concrete.fittedKernelParameters();
    concrete.optimize(observation);
    const Eigen::VectorXd after = concrete.fittedKernelParameters();
    const int route = concrete.rgminNewtonRouteForTesting();
    if (concrete.mpiContext().rank == 0)
        std::printf("LOO_EXACT_RFO route=%d failed=%d nprocs=%d\n", route,
                    concrete.failedOptim() ? 1 : 0,
                    concrete.mpiContext().nprocs);
    EXPECT_TRUE(concrete.failedOptim());
    EXPECT_TRUE(
        route == static_cast<int>(
                     funcmin::RgminOpt::NewtonRoute::UnavailableHessian) ||
        route ==
            static_cast<int>(funcmin::RgminOpt::NewtonRoute::SolverFailure))
        << "route " << route;
    ASSERT_EQ(after.size(), before.size());
    EXPECT_EQ(0, std::memcmp(
                     after.data(), before.data(),
                     sizeof(double) * static_cast<std::size_t>(before.size())));
    expectIdenticalParameters(after);
    int route_min = 0, route_max = 0;
    MPI_Allreduce(&route, &route_min, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&route, &route_max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    EXPECT_EQ(route_min, route_max);
}
#endif

TEST_F(DistributedObjectiveTest, OneInvalidRankRejectsTheCollectiveObjective)
{
    for (bool hssvd: {true, false}) {
        model.setHssvdBackend(hssvd);
        for (int block_size: {0, 4}) {
            model.backend().distributed().configure(block_size, 0);
            SCOPED_TRACE(::testing::Message()
                         << "hssvd=" << hssvd << " block_size=" << block_size);
            ASSERT_FALSE(geometry.blocks.empty());
            if (model.mpiContext().rank == 0)
                geometry.blocks.front().geometry.valid = false;
            double objective = 0.0;
            Eigen::VectorXd gradient;
            gpr::EnergyAndGradient result(objective, gradient);
            model.evaluateEnergyAndGradientFromGeometry(
                theta, geometry, x, indices, targets, result);
            EXPECT_TRUE(std::isnan(objective));
            ASSERT_EQ(gradient.size(), theta.size());
            EXPECT_EQ(gradient.squaredNorm(), 0.0);
        }
    }
}
#endif

}  // anonymous namespace

#ifdef GPR_LINALG_SCALAPACK
namespace {

// The harmonic two-atom fixture of the GP-OIE composition golden: two
// moving hydrogens, one pair type, three joint observations on the linear
// path, the leave-one-out objective through the HS-SVD basis.
struct HarmonicLooFixture {
    gpr::EigenMatrix x;
    Eigen::VectorXd x_ind;
    Eigen::VectorXd y;

    static gpr::AtomsConfiguration config()
    {
        gpr::AtomsConfiguration cfg;
        const gpr::Index_t n_atoms = 2;
        cfg.positions.resize(1, 3 * n_atoms);
        cfg.positions << 0.0, 0.0, 0.0, 0.0, 0.0, 3.5;
        cfg.is_frozen.resize(1, n_atoms);
        cfg.is_frozen.setConstant(MOVING_ATOM);
        cfg.id.resize(1, n_atoms);
        cfg.id << 0, 1;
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

    void configure(gpr::GaussianProcessRegression& gp) const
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
        params.check_derivative.value = "false";
        params.es_dist_metric.value = DistanceMetricType::EMD;
        params.fps_metric.value = DistanceMetricType::EMD;
        params.report_level.value = 0;
        gp.initialize(params, config());
        gp.setHyperparameterObjectiveMode(
            gpr::HyperparameterObjectiveMode::LOO);
        gp.setHssvdBackend(true);
        gp.setHssvdObjectiveContractions(true);
        gp.setHssvdDualLapackRrr(true);
        gp.setHssvdDualChopTolerance(1.0e-5);
        gp.setDisableOutputNormalization(true);
        gp.setJitterSigma2(0.0);
        gp.getLikGaussian().setSigma2(6.66233e-05);
    }

    HarmonicLooFixture()
    {
        const auto cfg = config();
        const Eigen::RowVectorXd reactant = cfg.positions.row(0);
        Eigen::RowVectorXd product = reactant;
        product(2) += 0.2;
        product(5) -= 0.2;
        gpr::Observation obs;
        obs.R.resize(3, 6);
        obs.E.resize(3, 1);
        obs.G.resize(3, 6);
        const double ts[3] = {0.0, 1.0, 0.75};
        for (int i = 0; i < 3; ++i) {
            const Eigen::RowVectorXd r =
                (1.0 - ts[i]) * reactant + ts[i] * product;
            obs.R.row(i) = r;
            obs.E(i, 0) = 0.5 * r.squaredNorm();
            obs.G.row(i) = r;
        }
        aux::AuxiliaryFunctionality aux_func;
        aux_func.assembleMatrixOfRepetitiveCoordinates(obs.R, x, x_ind);
        aux_func.assembleVectorFromEnergyAndGradient(obs, y);
    }
};

struct ProcessGroupModel : gpr::GaussianProcessRegression {
    using gpr::GaussianProcessRegression::
        assembleDirectionalCovarianceDerivativesFromGeometry;
    using gpr::GaussianProcessRegression::GaussianProcessRegression;
};

void expectBitwiseEqual(const gpr::EigenMatrix& a, const gpr::EigenMatrix& b,
                        const char* what)
{
    ASSERT_EQ(a.rows(), b.rows()) << what;
    ASSERT_EQ(a.cols(), b.cols()) << what;
    EXPECT_EQ(0, std::memcmp(a.data(), b.data(),
                             sizeof(double) * static_cast<size_t>(a.size())))
        << what << ": max |difference| " << (a - b).cwiseAbs().maxCoeff();
}

void expectSameAcrossRanks(const Eigen::VectorXd& values, const char* what)
{
    Eigen::VectorXd low = values, high = values;
    MPI_Allreduce(MPI_IN_PLACE, low.data(), static_cast<int>(low.size()),
                  MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, high.data(), static_cast<int>(high.size()),
                  MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    EXPECT_EQ(0, std::memcmp(low.data(), values.data(),
                             sizeof(double) * static_cast<size_t>(low.size())))
        << what;
    EXPECT_EQ(0, std::memcmp(high.data(), values.data(),
                             sizeof(double) * static_cast<size_t>(high.size())))
        << what;
}

}  // namespace

TEST(PairCurvatureMPI, OwnedValuesKeepEveryBitAcrossPanels)
{
    gpr::linalg::DistributedState::instance().initialize();
    const auto context =
        gpr::linalg::MpiContext::fromCommunicator(MPI_COMM_WORLD);
    const std::uint64_t patterns[] = {
        0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000001ULL,
        0x8000000000000001ULL, 0xbff0000000000000ULL, 0x7fefffffffffffffULL,
        0x7ff0000000000000ULL, 0x7ff8000000000042ULL};
    std::vector<double> values(131089, 0.0), expected(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        expected[i] = std::bit_cast<double>(patterns[i % 8]);
        if (i % context.nprocs == static_cast<std::size_t>(context.rank))
            values[i] = expected[i];
    }
    gpr::linalg::replicate_owned_values(values.data(), values.size(), context);
    EXPECT_EQ(0, std::memcmp(values.data(), expected.data(),
                             values.size() * sizeof(double)));
}

TEST(PairCurvatureMPI, DistributedTilesMatchSingleRankAndRejectInvalidGeometry)
{
    gpr::linalg::DistributedState::instance().initialize();
    auto self = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_SELF);
    auto world = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_WORLD);
    const auto context =
        gpr::linalg::MpiContext::fromCommunicator(MPI_COMM_WORLD);
    const HarmonicLooFixture fixture;
    for (double cutoff: {0.0, 3.8}) {
        ProcessGroupModel dense(self), distributed(world);
        for (auto* model: {&dense, &distributed}) {
            fixture.configure(*model);
            auto atoms = model->getAtomsConfig();
            atoms.pair_cutoff = cutoff;
            atoms.cell[0] = atoms.cell[4] = atoms.cell[8] = 8.0;
            model->updateConfiguration(atoms);
            model->setPairLocalDirectionalTiles(true);
            Eigen::VectorXd theta(2);
            theta << std::log(0.7), std::log(1.1);
            model->setParameters(theta);
        }
        gpr::TrainingKernelGeometry dense_geometry, distributed_geometry;
        ASSERT_TRUE(dense.prepareTrainingKernelGeometry(
            fixture.x, fixture.x_ind, dense_geometry));
        ASSERT_TRUE(distributed.prepareTrainingKernelGeometry(
            fixture.x, fixture.x_ind, distributed_geometry));
        Eigen::VectorXd channels;
        dense.extractUniqueIndices(fixture.x_ind, channels);
        Eigen::VectorXd direction(3);
        direction << 0.7, -0.3, 0.2;
        gpr::EigenMatrix first, second, reference_first, reference_second;
        ASSERT_TRUE(dense.assembleDirectionalCovarianceDerivativesFromGeometry(
            dense_geometry, fixture.x, fixture.x_ind, channels, direction,
            reference_first, reference_second, false));
        ASSERT_TRUE(
            distributed.assembleDirectionalCovarianceDerivativesFromGeometry(
                distributed_geometry, fixture.x, fixture.x_ind, channels,
                direction, first, second, false));
        expectBitwiseEqual(first, reference_first, "pair first derivative");
        expectBitwiseEqual(second, reference_second, "pair second derivative");
        const std::uint64_t owned =
            distributed.pair_local_directional_tiles_for_testing_;
        std::uint64_t total = 0;
        MPI_Allreduce(&owned, &total, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
        EXPECT_EQ(total, 6U);
        EXPECT_EQ(dense.pair_local_directional_tiles_for_testing_, 6U);

        if (context.rank == 0)
            distributed_geometry.blocks.front().geometry.valid = false;
        EXPECT_FALSE(
            distributed.assembleDirectionalCovarianceDerivativesFromGeometry(
                distributed_geometry, fixture.x, fixture.x_ind, channels,
                direction, first, second, false));
        EXPECT_EQ(first.size(), 0);
        EXPECT_EQ(second.size(), 0);
    }
}

// The MAP objective and its gradient at one theta, evaluated on the local
// process group (the dense path) and on the fitting communicator (the
// distributed path), agree to 1e-12 relative, and every rank holds the
// identical collective value. Both the leave-one-out objective the GP-OIE
// fixture fits and the marginal likelihood.
TEST(MapObjectiveProcessGroupTest, DenseAndDistributedPathsAgree)
{
    gpr::linalg::DistributedState::instance().initialize();
    auto self = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_SELF);
    auto world = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_WORLD);
    const HarmonicLooFixture fixture;
    ProcessGroupModel dense(self);
    ProcessGroupModel distributed(world);
    fixture.configure(dense);
    fixture.configure(distributed);
    gpr::TrainingKernelGeometry dense_geom, distributed_geom;
    ASSERT_TRUE(dense.prepareTrainingKernelGeometry(fixture.x, fixture.x_ind,
                                                    dense_geom));
    ASSERT_TRUE(distributed.prepareTrainingKernelGeometry(
        fixture.x, fixture.x_ind, distributed_geom));
    ASSERT_TRUE(dense_geom.pair_local.valid);
    ASSERT_TRUE(distributed_geom.pair_local.valid);
    Eigen::VectorXd unique_channels;
    dense.extractUniqueIndices(fixture.x_ind, unique_channels);

    const double thetas[2][2] = {{-0.5135846712344959, -3.993602992420567},
                                 {-0.6378560944483358, -9.527773460934268}};
    for (const bool leave_one_out: {true, false}) {
        for (const auto& t: thetas) {
            SCOPED_TRACE(::testing::Message()
                         << (leave_one_out ? "loo" : "nlml")
                         << " theta=" << t[0] << ", " << t[1]);
            Eigen::VectorXd w(2);
            w << t[0], t[1];
            // The operands of the objective, stage by stage: the reduced
            // covariance has one owner per tile, so the two groups hold the
            // same bits; the derivative tiles are rank-local.
            dense.setParameters(w);
            distributed.setParameters(w);
            gpr::EigenMatrix dense_cov, distributed_cov;
            ASSERT_TRUE(dense.evaluateTrainingCovarianceMatrixFromGeometry(
                dense_geom, fixture.x, fixture.x_ind, dense_cov, false));
            ASSERT_TRUE(
                distributed.evaluateTrainingCovarianceMatrixFromGeometry(
                    distributed_geom, fixture.x, fixture.x_ind, distributed_cov,
                    false));
            expectBitwiseEqual(distributed_cov, dense_cov,
                               "training covariance");
            for (Eigen::Index j = 0; j < 2; ++j) {
                Eigen::VectorXd direction = Eigen::VectorXd::Zero(2);
                direction(j) = 1.0;
                gpr::EigenMatrix dense_first, dense_second, distributed_first,
                    distributed_second;
                ASSERT_TRUE(
                    dense.assembleDirectionalCovarianceDerivativesFromGeometry(
                        dense_geom, fixture.x, fixture.x_ind, unique_channels,
                        direction, dense_first, dense_second, true));
                ASSERT_TRUE(
                    distributed
                        .assembleDirectionalCovarianceDerivativesFromGeometry(
                            distributed_geom, fixture.x, fixture.x_ind,
                            unique_channels, direction, distributed_first,
                            distributed_second, true));
                expectBitwiseEqual(distributed_first, dense_first,
                                   "first covariance derivative");
                expectBitwiseEqual(distributed_second, dense_second,
                                   "second covariance derivative");
            }
            double dense_energy = 0.0, distributed_energy = 0.0;
            Eigen::VectorXd dense_gradient, distributed_gradient;
            gpr::EnergyAndGradient dense_result(dense_energy, dense_gradient);
            gpr::EnergyAndGradient distributed_result(distributed_energy,
                                                      distributed_gradient);
            if (leave_one_out) {
                dense.evaluateLeaveOneOutEnergyAndGradientFromGeometry(
                    w, dense_geom, fixture.x, fixture.x_ind, fixture.y,
                    dense_result);
                distributed.evaluateLeaveOneOutEnergyAndGradientFromGeometry(
                    w, distributed_geom, fixture.x, fixture.x_ind, fixture.y,
                    distributed_result);
            } else {
                dense.evaluateEnergyAndGradientFromGeometry(
                    w, dense_geom, fixture.x, fixture.x_ind, fixture.y,
                    dense_result);
                distributed.evaluateEnergyAndGradientFromGeometry(
                    w, distributed_geom, fixture.x, fixture.x_ind, fixture.y,
                    distributed_result);
            }
            ASSERT_TRUE(std::isfinite(dense_energy));
            ASSERT_TRUE(std::isfinite(distributed_energy));
            ASSERT_EQ(dense_gradient.size(), 2);
            ASSERT_EQ(distributed_gradient.size(), 2);
            EXPECT_NEAR(distributed_energy, dense_energy,
                        1e-12 * std::abs(dense_energy));
            for (Eigen::Index j = 0; j < 2; ++j)
                EXPECT_NEAR(distributed_gradient(j), dense_gradient(j),
                            1e-12 * std::max(1.0, std::abs(dense_gradient(j))))
                    << j;
            Eigen::VectorXd collective(3);
            collective << distributed_energy, distributed_gradient(0),
                distributed_gradient(1);
            expectSameAcrossRanks(collective, "collective objective");
        }
    }
}
#endif

#ifdef GPR_LINALG_SCALAPACK
TEST(MapObjectiveProcessGroupTest, SplitObservationBlocksKeepGradientBits)
{
    auto self = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_SELF);
    auto world = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_WORLD);
    const HarmonicLooFixture fixture;
    for (int block_size: {4, 8}) {
        ProcessGroupModel local(self), distributed(world);
        for (auto* model: {&local, &distributed}) {
            fixture.configure(*model);
            model->setHssvdBackend(false);
            model->setScalapackBlockSize(block_size);
        }
        gpr::TrainingKernelGeometry local_geometry, distributed_geometry;
        ASSERT_TRUE(local.prepareTrainingKernelGeometry(
            fixture.x, fixture.x_ind, local_geometry));
        ASSERT_TRUE(distributed.prepareTrainingKernelGeometry(
            fixture.x, fixture.x_ind, distributed_geometry));
        const double parameters[][2] = {{-0.5, -1.1}, {0.8, -0.2}};
        for (const auto& values: parameters) {
            SCOPED_TRACE(::testing::Message()
                         << "block=" << block_size << " theta=" << values[0]
                         << "," << values[1]);
            Eigen::VectorXd theta(2);
            theta << values[0], values[1];
            double local_energy = 0.0, distributed_energy = 0.0;
            Eigen::VectorXd local_gradient, distributed_gradient;
            gpr::EnergyAndGradient local_result(local_energy, local_gradient);
            gpr::EnergyAndGradient distributed_result(distributed_energy,
                                                      distributed_gradient);
            local.evaluateEnergyAndGradientFromGeometry(
                theta, local_geometry, fixture.x, fixture.x_ind, fixture.y,
                local_result);
            distributed.evaluateEnergyAndGradientFromGeometry(
                theta, distributed_geometry, fixture.x, fixture.x_ind,
                fixture.y, distributed_result);
            ASSERT_TRUE(std::isfinite(local_energy));
            ASSERT_TRUE(std::isfinite(distributed_energy));
            ASSERT_TRUE(local_gradient.allFinite());
            ASSERT_EQ(local_gradient.size(), 2);
            ASSERT_EQ(distributed_gradient.size(), 2);
            EXPECT_EQ(0, std::memcmp(&local_energy, &distributed_energy,
                                     sizeof(double)));
            expectBitwiseEqual(distributed_gradient, local_gradient,
                               "gradient with split observation blocks");
        }
    }
}
#endif
