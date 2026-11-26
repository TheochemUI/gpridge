// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpr/AtomicDimer.h"
#include "gpr/Enums.h"
#include "gpr/ParameterDefaults.h"
#include "gpr/linalg/DistributedState.h"
#include "gpr/neb/GPNEB.h"
#include "gpr/neb/Session.h"
#include "gpr/optimization/GPMinimizer.h"
#include "gpr/policy/TrainingPolicy.h"
#include "gpr/potentials/AnalyticalPotentials.h"

#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
#include <mpi.h>
#endif

namespace {

void initializeMpi()
{
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    gpr::linalg::DistributedState::instance().initialize();
#endif
}

int worldRank()
{
    int rank = 0;
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    int up = 0;
    MPI_Initialized(&up);
    if (up) MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
    return rank;
}

int worldSize()
{
    int size = 1;
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    int up = 0;
    MPI_Initialized(&up);
    if (up) MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif
    return size;
}

void appendRaw(std::vector<std::uint8_t>& out, const void* data,
               std::size_t n_bytes)
{
    const auto* ptr = static_cast<const std::uint8_t*>(data);
    out.insert(out.end(), ptr, ptr + n_bytes);
}

void appendInt(std::vector<std::uint8_t>& out, int v)
{
    const std::int32_t fixed = static_cast<std::int32_t>(v);
    appendRaw(out, &fixed, sizeof(fixed));
}

void appendDouble(std::vector<std::uint8_t>& out, double v)
{
    appendRaw(out, &v, sizeof(v));
}

void appendVector(std::vector<std::uint8_t>& out, const Eigen::VectorXd& v)
{
    appendInt(out, static_cast<int>(v.size()));
    if (v.size() > 0) {
        appendRaw(out, v.data(),
                  sizeof(double) * static_cast<std::size_t>(v.size()));
    }
}

void expectRankBitIdenticalBytes(const std::vector<std::uint8_t>& local)
{
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    const int nprocs = worldSize();
    if (nprocs <= 1) return;
    const int local_len = static_cast<int>(local.size());
    std::vector<int> all_lens(static_cast<std::size_t>(nprocs), 0);
    MPI_Allgather(&local_len, 1, MPI_INT, all_lens.data(), 1, MPI_INT,
                  MPI_COMM_WORLD);
    for (int r = 0; r < nprocs; ++r) {
        ASSERT_EQ(all_lens[static_cast<std::size_t>(r)], local_len)
            << "Byte length mismatch on rank " << r;
    }
    if (local_len == 0) return;
    std::vector<std::uint8_t> gathered(
        static_cast<std::size_t>(local_len) * static_cast<std::size_t>(nprocs),
        0);
    MPI_Allgather(local.data(), local_len, MPI_BYTE, gathered.data(), local_len,
                  MPI_BYTE, MPI_COMM_WORLD);
    for (int r = 1; r < nprocs; ++r) {
        EXPECT_EQ(0, std::memcmp(gathered.data(),
                                 gathered.data() +
                                     static_cast<std::size_t>(r) *
                                         static_cast<std::size_t>(local_len),
                                 static_cast<std::size_t>(local_len)))
            << "Bit-identity mismatch between rank 0 and rank " << r;
    }
#else
    (void)local;
#endif
}

gpr::AtomsConfiguration makeTwoAtoms(double z_sep = 1.5)
{
    gpr::AtomsConfiguration cfg;
    const gpr::Index_t n_atoms = 2;
    cfg.positions.resize(1, 3 * n_atoms);
    cfg.positions << 0.0, 0.0, 0.0, 0.0, 0.0, z_sep;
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

gpr::InputParameters makeNebGpParams()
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
    params.max_iter.value = 2;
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

gpr::InputParameters makeDimerParams()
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
    p.num_bigiter.value = 3;
    p.num_iter.value = 3;
    p.islarge_num_iter.value = 2;
    p.eval_image1.value = 0;
    p.load_file.value = "none";
    p.save_file.value = "none";
    p.debug_level.value = 0;
    p.report_level.value = 0;
    p.cell_dimensions.value[0] = 10.0;
    p.cell_dimensions.value[4] = 10.0;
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
    p.max_iter.value = 5;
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
    p.rotation_removal_projection_threshold.value =
        std::numeric_limits<double>::infinity();
    return p;
}

std::pair<double, Eigen::VectorXd> ljOracle(const Eigen::VectorXd& x)
{
    const std::vector<double> coords(x.data(), x.data() + x.size());
    const auto [energy, gradient] =
        gpr::potentials::lj_energy_gradient(coords, 1.0, 1.0);
    return {energy, Eigen::Map<const Eigen::VectorXd>(gradient.data(),
                                                      gradient.size())};
}

Eigen::VectorXd pairAt(double distance)
{
    Eigen::VectorXd x(6);
    x << 0.0, 0.0, 0.0, distance, 0.0, 0.0;
    return x;
}

std::vector<std::uint8_t> runAllEnginesWithPolicy(
    const gpr::policy::TrainingPolicy* policy)
{
    std::vector<std::uint8_t> bytes;

    // 1. gp_minimize
    {
        const auto atoms = makeTwoAtoms(1.5);
        gpr::optim::MinimizationConfig cfg;
        cfg.max_iter = 4;
        cfg.max_oracle_calls = 12;
        cfg.gp_train_iter = 3;
        cfg.n_initial_perturb = 2;
        cfg.perturb_scale = 0.03;
        cfg.trust_radius = 0.08;
        cfg.max_move = 0.05;
        cfg.conv_tol = 1e-8;
        cfg.seed = 42;
        cfg.use_hssvd_solver = false;
        const auto res =
            gpr::optim::gp_minimize(ljOracle, pairAt(1.38), atoms, cfg, policy);
        appendInt(bytes, res.converged ? 1 : 0);
        appendInt(bytes, res.oracle_calls);
        appendInt(bytes, res.total_iterations);
        appendDouble(bytes, res.e_final);
        appendVector(bytes, res.x_final);
        appendVector(bytes, res.g_final);
    }

    // 2. Non-session gpNEB
    {
        const auto params = makeNebGpParams();
        const auto atoms = makeTwoAtoms(1.5);
        gpr::neb::GPNEBConfig cfg;
        cfg.mode = gpr::neb::NEBMode::GP_OIE;
        cfg.use_idpp = false;
        cfg.sidpp_geodesic = false;
        cfg.use_hssvd_solver = false;
        cfg.max_outer_iter = 3;
        cfg.max_inner_iter = 2;
        cfg.climbing_image = false;
        cfg.verbose = false;
        cfg.band_refinement_max = 0;
        cfg.band_midpoint_certificate = false;
        cfg.ci_index_certificate = false;
        cfg.conv_tol = 1e-10;
        cfg.gp_setup = [params, atoms](gpr::InputParameters& out_p,
                                       gpr::AtomsConfiguration& out_a) {
            out_p = params;
            out_a = atoms;
        };
        cfg.training_policy = policy;
        const auto res = gpr::neb::gpNEB(ljOracle, pairAt(1.3), pairAt(1.7), 3,
                                         cfg, nullptr);
        appendInt(bytes, res.oracle_calls);
        appendInt(bytes, res.hyperparameter_refits);
        appendInt(bytes, res.fixed_theta_refreshes);
        if (res.path != nullptr) {
            appendInt(bytes, res.path->numImages());
            for (int i = 0; i < res.path->numImages(); ++i) {
                appendDouble(bytes, res.path->image(i).energy);
                appendVector(bytes, res.path->image(i).positions);
            }
        }
    }

    // 3. Session gpNEB
    {
        const auto params = makeNebGpParams();
        const auto atoms = makeTwoAtoms(1.5);
        gpr::neb::ActiveLearningSession session;
        session.gp_setup = [params, atoms](gpr::InputParameters& out_p,
                                           gpr::AtomsConfiguration& out_a) {
            out_p = params;
            out_a = atoms;
        };
        gpr::neb::GPNEBConfig cfg;
        cfg.mode = gpr::neb::NEBMode::GP_OIE;
        cfg.use_idpp = false;
        cfg.sidpp_geodesic = false;
        cfg.use_hssvd_solver = false;
        cfg.max_outer_iter = 3;
        cfg.max_inner_iter = 2;
        cfg.climbing_image = false;
        cfg.verbose = false;
        cfg.band_refinement_max = 0;
        cfg.band_midpoint_certificate = false;
        cfg.ci_index_certificate = false;
        cfg.conv_tol = 1e-10;
        cfg.gp_setup = session.gp_setup;
        cfg.training_policy = policy;
        const auto res = gpr::neb::gpNEB(ljOracle, pairAt(1.3), pairAt(1.7), 3,
                                         cfg, &session);
        appendInt(bytes, res.oracle_calls);
        appendInt(bytes, res.hyperparameter_refits);
        appendInt(bytes, res.fixed_theta_refreshes);
        appendInt(bytes, static_cast<int>(session.training_obs.R.rows()));
        if (res.path != nullptr) {
            appendInt(bytes, res.path->numImages());
            for (int i = 0; i < res.path->numImages(); ++i) {
                appendDouble(bytes, res.path->image(i).energy);
                appendVector(bytes, res.path->image(i).positions);
            }
        }
    }

    // 4. AtomicDimer
    {
        auto params = makeDimerParams();
        auto atoms_cfg = makeTwoAtoms(3.5);
        pot::PotentialWrapper pot([]([[maybe_unused]] long N, const double* R,
                                     const int*, double* F, double* U, double*,
                                     const double*) {
            const double k = 1.0, r0 = 2.9;
            const double dx = R[3] - R[0];
            const double dy = R[4] - R[1];
            const double dz = R[5] - R[2];
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < 1e-10) r = 1e-10;
            const double dr = r - r0;
            if (U) *U = 0.5 * k * dr * dr;
            const double f_mag = -k * dr / r;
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
        dimer.setHdf5TraceEnabled(false);
        dimer.initialize(params, init_obs, init_mid, orient, atoms_cfg);
        dimer.setTrainingPolicy(policy);
        dimer.execute(pot);
        appendInt(bytes, static_cast<int>(dimer.getTotalForceCalls()));
        appendInt(bytes, static_cast<int>(dimer.getTotalGPRForceCalls()));
        appendDouble(bytes, dimer.getFinalEnergy());
        appendVector(bytes, dimer.getFinalCoordOfMidPoint());
    }

    return bytes;
}

/// Root-consistent reference policy exercising all 5 hooks deterministically.
struct ReferenceCompositePolicy : gpr::policy::TrainingPolicy {
    bool should_call_oracle(
        const gpr::policy::SearchState& state) const override
    {
        if (!state.engine_would_call_oracle) return false;
        if (state.role != gpr::policy::OracleRole::InitialDesign &&
            state.oracle_calls >= 3 && (state.oracle_calls % 4) == 1 &&
            std::isfinite(state.posterior_variance)) {
            return false;
        }
        return true;
    }

    std::vector<int> select_training_points(
        const std::vector<gpr::policy::CandidatePoint>& candidates,
        const std::vector<Eigen::VectorXd>& current_set) const override
    {
        gpr::policy::DistanceDedupPolicy dedup(1e-4);
        return dedup.select_training_points(candidates, current_set);
    }

    std::vector<int> retain_training_rows(
        const std::vector<Eigen::VectorXd>& rows) const override
    {
        return gpr::policy::farthestPointIndices(rows, 3);
    }

    bool should_retrain_hyperparameters(
        const gpr::policy::SearchState& state) const override
    {
        if (!state.engine_would_retrain) return false;
        return state.oracle_calls < 4;
    }

    bool should_rebuild_factor(
        const gpr::policy::SearchState& state) const override
    {
        return (state.iteration % 2) == 0 ? true
                                          : state.engine_would_rebuild_factor;
    }
};

/// Deliberately returns opposite/destructive answers on non-root ranks so any
/// missing rank-0 broadcast causes immediate divergence or non-zero counter.
struct RankDivergentPolicy : ReferenceCompositePolicy {
    mutable int root_invocations = 0;
    mutable int non_root_invocations = 0;

    bool should_call_oracle(
        const gpr::policy::SearchState& state) const override
    {
        if (worldRank() != 0) {
            ++non_root_invocations;
            return !ReferenceCompositePolicy::should_call_oracle(state);
        }
        ++root_invocations;
        return ReferenceCompositePolicy::should_call_oracle(state);
    }

    std::vector<int> select_training_points(
        const std::vector<gpr::policy::CandidatePoint>& candidates,
        const std::vector<Eigen::VectorXd>& current_set) const override
    {
        if (worldRank() != 0) {
            ++non_root_invocations;
            return {};
        }
        ++root_invocations;
        return ReferenceCompositePolicy::select_training_points(candidates,
                                                                current_set);
    }

    std::vector<int> retain_training_rows(
        const std::vector<Eigen::VectorXd>& rows) const override
    {
        if (worldRank() != 0) {
            ++non_root_invocations;
            return {};
        }
        ++root_invocations;
        return ReferenceCompositePolicy::retain_training_rows(rows);
    }

    bool should_retrain_hyperparameters(
        const gpr::policy::SearchState& state) const override
    {
        if (worldRank() != 0) {
            ++non_root_invocations;
            return !ReferenceCompositePolicy::should_retrain_hyperparameters(
                state);
        }
        ++root_invocations;
        return ReferenceCompositePolicy::should_retrain_hyperparameters(state);
    }

    bool should_rebuild_factor(
        const gpr::policy::SearchState& state) const override
    {
        if (worldRank() != 0) {
            ++non_root_invocations;
            return !ReferenceCompositePolicy::should_rebuild_factor(state);
        }
        ++root_invocations;
        return ReferenceCompositePolicy::should_rebuild_factor(state);
    }
};

}  // namespace

TEST(PolicyMpiTest, RankDivergentPolicyMatchesRootAndNeverCallsNonRoot)
{
    initializeMpi();

    ReferenceCompositePolicy reference;
    RankDivergentPolicy divergent;

    const auto ref_bytes = runAllEnginesWithPolicy(&reference);
    const auto div_bytes = runAllEnginesWithPolicy(&divergent);

    if (worldRank() == 0) {
        EXPECT_GT(divergent.root_invocations, 0);
        EXPECT_EQ(divergent.non_root_invocations, 0);
    } else {
        EXPECT_EQ(divergent.non_root_invocations, 0);
    }

    expectRankBitIdenticalBytes(ref_bytes);
    expectRankBitIdenticalBytes(div_bytes);
    ASSERT_EQ(div_bytes.size(), ref_bytes.size());
    EXPECT_EQ(
        0, std::memcmp(div_bytes.data(), ref_bytes.data(), div_bytes.size()));

    const char* sig_path = std::getenv("GPR_POLICY_SIGNATURE_PATH");
    if (sig_path != nullptr && sig_path[0] != '\0' && worldRank() == 0) {
        std::ofstream out(sig_path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.good());
        out.write(reinterpret_cast<const char*>(div_bytes.data()),
                  static_cast<std::streamsize>(div_bytes.size()));
        ASSERT_TRUE(out.good());
    }
}

TEST(PolicyMpiTest, BuiltInRecipesAndHooksOffAreBitIdenticalAcrossRanks)
{
    initializeMpi();

    const auto null_bytes = runAllEnginesWithPolicy(nullptr);
    gpr::policy::DefaultTrainingPolicy def;
    const auto def_bytes = runAllEnginesWithPolicy(&def);
    expectRankBitIdenticalBytes(null_bytes);
    expectRankBitIdenticalBytes(def_bytes);
    ASSERT_EQ(null_bytes.size(), def_bytes.size());
    EXPECT_EQ(
        0, std::memcmp(null_bytes.data(), def_bytes.data(), null_bytes.size()));

    gpr::policy::SizeCapPolicy cap(3);
    expectRankBitIdenticalBytes(runAllEnginesWithPolicy(&cap));

    gpr::policy::DistanceDedupPolicy dedup(0.05);
    expectRankBitIdenticalBytes(runAllEnginesWithPolicy(&dedup));

    gpr::policy::VarianceThresholdPolicy vgate(1e-3);
    expectRankBitIdenticalBytes(runAllEnginesWithPolicy(&vgate));

    gpr::policy::FreezeHyperparametersPolicy freeze(2);
    expectRankBitIdenticalBytes(runAllEnginesWithPolicy(&freeze));
}

TEST(PolicyMpiTest, RootExceptionPropagatesToAllRanksWithoutDeadlock)
{
    initializeMpi();

    struct ThrowingPolicy : gpr::policy::TrainingPolicy {
        bool invalid_arg = true;
        [[noreturn]] void fail() const
        {
            if (invalid_arg) throw std::invalid_argument("policy bad arg");
            throw std::runtime_error("policy runtime failure");
        }
        bool should_call_oracle(const gpr::policy::SearchState&) const override
        {
            fail();
        }
        std::vector<int> select_training_points(
            const std::vector<gpr::policy::CandidatePoint>&,
            const std::vector<Eigen::VectorXd>&) const override
        {
            fail();
        }
        bool should_retrain_hyperparameters(
            const gpr::policy::SearchState&) const override
        {
            fail();
        }
        bool should_rebuild_factor(
            const gpr::policy::SearchState&) const override
        {
            fail();
        }
        std::vector<int> retain_training_rows(
            const std::vector<Eigen::VectorXd>&) const override
        {
            fail();
        }
    };

    ThrowingPolicy bad_arg_policy;
    bad_arg_policy.invalid_arg = true;
    gpr::policy::SearchState state;
    EXPECT_THROW(
        (void)gpr::policy::consensusShouldCallOracle(bad_arg_policy, state),
        std::invalid_argument);
    EXPECT_THROW((void)gpr::policy::consensusShouldRetrainHyperparameters(
                     bad_arg_policy, state),
                 std::invalid_argument);
    EXPECT_THROW(
        (void)gpr::policy::consensusShouldRebuildFactor(bad_arg_policy, state),
        std::invalid_argument);
    EXPECT_THROW((void)gpr::policy::consensusSelectTrainingPoints(
                     bad_arg_policy, {}, {}),
                 std::invalid_argument);
    EXPECT_THROW(
        (void)gpr::policy::consensusRetainTrainingRows(bad_arg_policy, {}),
        std::invalid_argument);

    ThrowingPolicy runtime_err_policy;
    runtime_err_policy.invalid_arg = false;
    EXPECT_THROW(
        (void)gpr::policy::consensusShouldCallOracle(runtime_err_policy, state),
        std::runtime_error);
    EXPECT_THROW(
        (void)gpr::policy::consensusRetainTrainingRows(runtime_err_policy, {}),
        std::runtime_error);
}
