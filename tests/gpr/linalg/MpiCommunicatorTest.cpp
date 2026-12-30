// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../../gpr/auxiliary/AdditionalFunctionality.h"
#include "../../../gpr/covariance_functions/AdditivePairKernel.h"
#include "../../../gpr/covariance_functions/ManifoldEnergyForceKernel.h"
#include "../../../gpr/covariance_functions/SpeciesEnvironmentKernel.h"
#include "../../../gpr/linalg/MpiCollectives.h"
#include "../../../gpr/linalg/MpiCommunicator.h"
#include "../../../gpr/linalg/MpiStart.h"
#include "../../../gpr/linalg/ProbeExecutor.h"
#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../gpr/ml/laplace/SteinVariational.h"
#include "../../../gpr/neb/GPNEB.h"
#include "../../../gpr/optimization/SketchedHessianH0.h"
#include "../../../managers/MpiLifetime.h"
#include "../../support/MappedFiles.h"
#ifdef GPR_LINALG_SCALAPACK
#include <Eigen/Cholesky>

#include "../../../gpr/linalg/Backend.h"
#include "../../../gpr/linalg/DistributedState.h"
#include "../../../gpr/linalg/ScalapackLib.h"
#include "../../../gpr/linalg/ScalapackPDPotrfInverse.h"
#include "../../../gpr/ml/PhaseTimers.h"
#include "../../../gpr/ml/RFFModel.h"
#endif

namespace {
std::optional<std::string> environment(const char* name)
{
    const char* value = std::getenv(name);
    return value ? std::optional<std::string>(value) : std::nullopt;
}

/// The transports that the caller of this test chose, read before any test.
const std::optional<std::string> callers_transports =
    environment("OMPI_MCA_btl");

/// Replaces the launcher's variables for the life of this object.
class Launch {
public:
    explicit Launch(
        std::initializer_list<std::pair<const char*, const char*>> variables)
    {
        for (const char* name:
             {"OMPI_COMM_WORLD_SIZE", "OMPI_COMM_WORLD_LOCAL_SIZE", "PMIX_RANK",
              "PMI_RANK", "SLURM_STEP_NUM_NODES", "OMPI_MCA_btl"}) {
            before_.emplace_back(name, environment(name));
            unsetenv(name);
        }
        for (const auto& variable: variables)
            setenv(variable.first, variable.second, 1);
    }

    ~Launch()
    {
        for (const auto& variable: before_) {
            if (variable.second)
                setenv(variable.first, variable.second->c_str(), 1);
            else
                unsetenv(variable.first);
        }
    }

    Launch(const Launch&) = delete;
    Launch& operator=(const Launch&) = delete;

private:
    std::vector<std::pair<const char*, std::optional<std::string>>> before_;
};

/// What Open MPI reads while MPI starts under this launch.
std::optional<std::string> transportsDuringStart()
{
    const gpr::linalg::UnneededTransportsHidden hidden;
    return environment("OMPI_MCA_btl");
}

void initializeMpi()
{
    static int argc = 0;
    static char** argv = nullptr;
    static gpr::MpiLifetime lifetime(argc, argv);
}

#ifdef GPR_HAVE_MPI
/// Two hydrogen atoms that both move.
gpr::AtomsConfiguration hydrogenPair()
{
    gpr::AtomsConfiguration conf;
    conf.positions.resize(1, 6);
    conf.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    conf.is_frozen.setZero(1, 2);
    conf.id.resize(1, 2);
    conf.id << 0, 1;
    conf.atomicNrs.setConstant(1, 2, 1);
    conf.type.setZero(1, 2);
    conf.atoms_mov.resize(2);
    conf.atoms_mov.type.setZero(1, 2);
    conf.atoms_mov.positions = conf.positions;
    conf.pairtype.setZero(1, 1);
    conf.n_pt = 1;
    return conf;
}

void configureKernel(gpr::GaussianProcessRegression& model,
                     const gpr::AtomsConfiguration& conf)
{
    gpr::InputParameters parameters;
    parameters.report_level.value = 0;
    model.initialize(parameters, conf);
    auto& kernel = model.getSexpAtCovarianceFunction();
    kernel.getLengthScaleRef().resize(1, 1);
    kernel.setLengthScale(0.7);
    kernel.setMagnSigma2(1.7);
    kernel.setConfInfo(conf);
}

/// Energy and gradient rows of the pair at growing distances.
struct PairRows {
    explicit PairRows(Eigen::Index count)
    {
        gpr::Coord positions = gpr::Coord::Zero(count, 6);
        for (Eigen::Index row = 0; row < count; ++row)
            positions(row, 3) = 0.9 + 0.1 * row;
        aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
            positions, packed, indices);
    }

    gpr::EigenMatrix packed;
    Eigen::VectorXd indices;
};
#endif
}  // namespace

// A process without a launcher has no peer. The shared-memory transport would
// leave its segment in /dev/shm, because only a launcher's daemon removes it.
TEST(MpiStartTest, AProcessWithoutALauncherHidesTheTransportsToPeers)
{
    const Launch launch({});
    EXPECT_EQ(transportsDuringStart(), "^ofi,sm,uct");
    EXPECT_EQ(environment("OMPI_MCA_btl"), std::nullopt);
}

// A job script can start a program without a launcher inside a step of
// several nodes.
TEST(MpiStartTest, TheSizeOfTheStepDoesNotGiveALoneProcessAPeer)
{
    const Launch launch({{"SLURM_STEP_NUM_NODES", "2"}});
    EXPECT_EQ(transportsDuringStart(), "^ofi,sm,uct");
}

// Open MPI 5 joins no PMI-1 or PMI-2 launch. Under `srun --mpi=pmi2` each
// process is a world of its own, however many the step has.
TEST(MpiStartTest, ALauncherThatOpenMpiCannotJoinGivesNoPeer)
{
    const Launch step({{"PMI_RANK", "1"}, {"SLURM_STEP_NUM_NODES", "1"}});
    EXPECT_EQ(transportsDuringStart(), "^ofi,sm,uct");
    EXPECT_EQ(environment("OMPI_MCA_btl"), std::nullopt);
}

TEST(MpiStartTest, RanksOnOneNodeHideLibfabricAlone)
{
    {
        const Launch launch({{"OMPI_COMM_WORLD_SIZE", "4"},
                             {"OMPI_COMM_WORLD_LOCAL_SIZE", "4"},
                             {"PMIX_RANK", "0"}});
        EXPECT_EQ(transportsDuringStart(), "^ofi");
        EXPECT_EQ(environment("OMPI_MCA_btl"), std::nullopt);
    }
    const Launch step({{"PMIX_RANK", "0"}, {"SLURM_STEP_NUM_NODES", "1"}});
    EXPECT_EQ(transportsDuringStart(), "^ofi");
}

TEST(MpiStartTest, RanksOnSeveralOrUnknownNodesKeepEveryTransport)
{
    {
        const Launch launch({{"OMPI_COMM_WORLD_SIZE", "4"},
                             {"OMPI_COMM_WORLD_LOCAL_SIZE", "2"},
                             {"PMIX_RANK", "0"}});
        EXPECT_EQ(transportsDuringStart(), std::nullopt);
    }
    {
        const Launch step({{"PMIX_RANK", "0"}, {"SLURM_STEP_NUM_NODES", "2"}});
        EXPECT_EQ(transportsDuringStart(), std::nullopt);
    }
    const Launch unknown({{"PMIX_RANK", "0"}});
    EXPECT_EQ(transportsDuringStart(), std::nullopt);
}

TEST(MpiStartTest, TheChoiceOfTheCallerStays)
{
    const Launch launch({{"OMPI_MCA_btl", "self,tcp"}});
    EXPECT_EQ(transportsDuringStart(), "self,tcp");
    EXPECT_EQ(environment("OMPI_MCA_btl"), "self,tcp");
}

TEST(MpiStartTest, AnExclusionListStillHidesUnneededTransports)
{
    {
        const Launch launch({{"OMPI_MCA_btl", "^uct,ofi"}});
        EXPECT_EQ(transportsDuringStart(), "^uct,ofi,sm");
        EXPECT_EQ(environment("OMPI_MCA_btl"), "^uct,ofi");
    }
    {
        const Launch step({{"OMPI_MCA_btl", "^uct"},
                           {"PMIX_RANK", "0"},
                           {"SLURM_STEP_NUM_NODES", "1"}});
        EXPECT_EQ(transportsDuringStart(), "^uct,ofi");
        EXPECT_EQ(environment("OMPI_MCA_btl"), "^uct");
    }
    {
        const Launch step({{"OMPI_MCA_btl", "^uct,ofi"},
                           {"PMIX_RANK", "0"},
                           {"SLURM_STEP_NUM_NODES", "1"}});
        EXPECT_EQ(transportsDuringStart(), "^uct,ofi");
        EXPECT_EQ(environment("OMPI_MCA_btl"), "^uct,ofi");
    }
}

TEST(SketchedHessianTest, FailedRebuildInvalidatesTheFactors)
{
    gpr::optim::SketchedHessianH0 sketch(6, 3, 42);
    const Eigen::VectorXd q = Eigen::VectorXd::LinSpaced(6, 1.0, 6.0);
    auto identity = [](const Eigen::VectorXd& v) { return v; };
    sketch.rebuild(identity);
    ASSERT_TRUE(sketch.ready());
    EXPECT_TRUE(sketch.apply(q, 1.0).isApprox(q));
    EXPECT_THROW(sketch.rebuild([](const Eigen::VectorXd&) -> Eigen::VectorXd {
        throw std::runtime_error("invalid Hessian action");
    }),
                 std::runtime_error);
    EXPECT_FALSE(sketch.ready());
    EXPECT_TRUE(sketch.apply(q, 0.5).isApprox(0.5 * q));
    sketch.rebuild(identity);
    EXPECT_THROW(sketch.rebuild([](const Eigen::VectorXd& v) {
        return Eigen::VectorXd::Constant(
            v.size(), std::numeric_limits<double>::quiet_NaN());
    }),
                 std::runtime_error);
    EXPECT_FALSE(sketch.ready());
    EXPECT_THROW(sketch.rebuild([](const Eigen::VectorXd& v) {
        return Eigen::VectorXd::Zero(v.size() - 1);
    }),
                 std::invalid_argument);
    EXPECT_FALSE(sketch.ready());
    sketch.rebuild(identity);
    EXPECT_TRUE(sketch.ready());
    EXPECT_TRUE(sketch.apply(q, 1.0).isApprox(q));
}

TEST(MpiCommunicatorTest, LocalViewHasNoCollectives)
{
    const auto view = gpr::linalg::MpiContext::local();
    EXPECT_EQ(view.rank, 0);
    EXPECT_EQ(view.nprocs, 1);
    EXPECT_FALSE(view.is_distributed());
    EXPECT_EQ(gpr::linalg::rank_flags(0x15u, view), 0x15u);
    EXPECT_FALSE(gpr::linalg::any_rank(false, view));
    EXPECT_TRUE(gpr::linalg::any_rank(true, view));
}

#ifdef GPR_HAVE_MPI
TEST(MpiStartTest, ADriverWithoutALauncherMapsNoSharedSegment)
{
    initializeMpi();
    EXPECT_EQ(environment("OMPI_MCA_btl"), callers_transports);
    if (!gpr::linalg::startsAlone() || callers_transports) return;
    const std::optional<bool> mapped = gpr_test::mapsFile("sm_segment");
    if (!mapped) GTEST_SKIP() << "this system has no /proc/self/maps";
    EXPECT_FALSE(*mapped);
}

TEST(MpiCommunicatorTest, ParticleGradientsAgreeWithSerialEvenOnIdleRanks)
{
    initializeMpi();
    using gpr::laplace::SteinVariational;
    using gpr::linalg::MpiContext;
    const auto world = MpiContext::world();
    auto make = [] {
        SteinVariational solver;
        solver.initFromCCD(Eigen::VectorXd::Zero(1),
                           Eigen::MatrixXd::Identity(1, 1));
        return solver;
    };
    const auto normal = [](const Eigen::VectorXd& x) -> Eigen::VectorXd {
        return -x;
    };
    auto serial = make();
    auto shared = make();
    EXPECT_EQ(serial.fit(normal, 3, 0.05, 0.0, MpiContext::local()), 3);
    int calls = 0;
    auto counted = [&](const Eigen::VectorXd& x) {
        ++calls;
        return normal(x);
    };
    EXPECT_EQ(shared.fit(counted, 3, 0.05, 0.0, world), 3);
    EXPECT_EQ(calls, 3 * ((3 + world.nprocs - 1 - world.rank) / world.nprocs));
    ASSERT_EQ(shared.numParticles(), 3U);
    for (std::size_t i = 0; i < 3; ++i)
        EXPECT_EQ(std::bit_cast<std::uint64_t>(shared.particles()[i][0]),
                  std::bit_cast<std::uint64_t>(serial.particles()[i][0]));

    // Only the owner of the negative axial point sees the bad value.
    for (int size: {0, 1, 2}) {
        auto solver = make();
        auto malformed = [&](const Eigen::VectorXd& x) -> Eigen::VectorXd {
            if (x[0] >= 0.0) return normal(x);
            return Eigen::VectorXd::Constant(
                size,
                size == 1 ? std::numeric_limits<double>::quiet_NaN() : 0.0);
        };
        const auto before = solver.particles();
        EXPECT_EQ(solver.fit(malformed, 3, 0.05, 0.0, world), 0);
        EXPECT_FALSE(solver.fitted());
        EXPECT_EQ(solver.particles(), before);
    }
    auto throwing = [&](const Eigen::VectorXd& x) {
        if (x[0] < 0.0) throw std::invalid_argument("invalid particle");
        return normal(x);
    };
    EXPECT_THROW((void)shared.fit(throwing, 1, 0.05, 0.0, world),
                 std::invalid_argument);
    EXPECT_FALSE(shared.fitted());
}

TEST(MpiCommunicatorTest, StatusAgreementRetainsEachIndependentFlag)
{
    initializeMpi();
    using namespace gpr::linalg;
    const auto world = MpiContext::world();
    EXPECT_FALSE(any_rank(false, world));
    EXPECT_TRUE(any_rank(true, world));
    for (int owner = 0; owner < world.nprocs; ++owner) {
        EXPECT_TRUE(any_rank(world.rank == owner, world));
        const unsigned mine =
            (world.rank == owner ? 1u : 0u) | (world.rank == 0 ? 4u : 0u);
        EXPECT_EQ(rank_flags(mine, world), 5u);
        EXPECT_EQ(rank_flags(mine, MpiContext::local()), mine);
    }
    EXPECT_EQ(rank_flags(0u, world), 0u);
}

TEST(MpiCommunicatorTest, RoundRobinProbesKeepTheOwnersZeroSignAndSubnormals)
{
    initializeMpi();
    using namespace gpr::linalg;
    const auto world = MpiContext::world();
    const auto probe = [](int i) {
        const double tiny = std::numeric_limits<double>::denorm_min();
        return i % 3 == 0 ? -0.0 : (i % 3 == 1 ? -tiny : tiny);
    };
    const int count = 3 * world.nprocs + 1;
    const auto values = ProbeExecutor{}.run(
        count, probe, KernelInverse::Kind::RankLocal, world);
    ASSERT_EQ(values.size(), count);
    for (int i = 0; i < count; ++i)
        EXPECT_EQ(std::bit_cast<std::uint64_t>(values(i)),
                  std::bit_cast<std::uint64_t>(probe(i)))
            << i;
}

TEST(MpiCommunicatorTest, OwnerBitsSurviveTheFinalPartialPanel)
{
    initializeMpi();
    const auto world = gpr::linalg::MpiContext::world();
    const auto bits = [](std::size_t i) -> std::uint64_t {
        if (i % 7 == 0) return 0x8000000000000000ULL;
        if (i % 7 == 1) return 0x7ff8000000000000ULL | i;
        return std::bit_cast<std::uint64_t>(-0.75 * static_cast<double>(i));
    };
    std::vector<double> data(131072 + 11, 0.0);
    for (std::size_t i = world.rank; i < data.size(); i += world.nprocs)
        data[i] = std::bit_cast<double>(bits(i));
    gpr::linalg::replicate_owned_values(data.data(), data.size(), world);
    for (std::size_t i = 0; i < data.size(); ++i)
        ASSERT_EQ(std::bit_cast<std::uint64_t>(data[i]), bits(i)) << i;
}

TEST(MpiCommunicatorTest, CompensatedReductionPreservesCrossRankRoundingError)
{
    initializeMpi();
    const auto world = gpr::linalg::MpiContext::world();
    for (int owner = 0; owner < world.nprocs; ++owner) {
        for (int exponent: {-400, 0, 400}) {
            for (double sign: {-1.0, 1.0}) {
                SCOPED_TRACE(::testing::Message()
                             << "owner=" << owner << " exponent=" << exponent
                             << " sign=" << sign);
                const double small = std::ldexp(sign, exponent);
                const double large = std::ldexp(sign, exponent + 53);
                gpr::linalg::CompensatedSum local;
                if (world.rank == owner) {
                    local.add(large);
                    local.add(small);
                }
                if (world.rank == (owner + 1) % world.nprocs) local.add(small);
                gpr::linalg::compensated_sum_bcast(&local, 1, world);
                EXPECT_EQ(local.value(), large + 2.0 * small);
            }
        }
    }
}

TEST(MpiCommunicatorTest, ExactReductionsCarryValuesAndExceptionsTogether)
{
    initializeMpi();
    const auto world = gpr::linalg::MpiContext::world();
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double big = std::numeric_limits<double>::max();
    const double inf = std::numeric_limits<double>::infinity();
    for (int owner = 0; owner < world.nprocs; ++owner) {
        gpr::linalg::ExactSum sums[6];
        if (world.rank == owner) {
            sums[0].addSquare(big);
            sums[0].addProduct(tiny, 0.5);
            sums[1].add(inf);
            sums[2].add(-inf);
            sums[3].add(inf);
            sums[4].addProduct(0.0, inf);
            sums[5].add(-0x1p800);
        }
        if (world.rank == (owner + 1) % world.nprocs) {
            sums[0].addSquare(big, true);
            sums[0].addProduct(tiny, 0.5);
            sums[3].add(-inf);
            sums[5].add(0x1p800);
        }
        sums[5].add(-tiny);
        gpr::linalg::exact_sum_bcast(sums, 6, world);
        EXPECT_EQ(sums[0].value(), tiny);
        EXPECT_EQ(sums[1].value(), inf);
        EXPECT_EQ(sums[2].value(), -inf);
        EXPECT_TRUE(std::isnan(sums[3].value()));
        EXPECT_TRUE(std::isnan(sums[4].value()));
        EXPECT_EQ(sums[5].value(), -world.nprocs * tiny);

        // The replicated sum can participate in another reduction.
        sums[0].add(tiny);
        gpr::linalg::exact_sum_bcast(sums, 1, world);
        EXPECT_EQ(sums[0].value(), 2 * world.nprocs * tiny);
    }
}

TEST(MpiCommunicatorTest, ExactSumWidthsPreserveTheSmallestContributions)
{
    initializeMpi();
    const auto world = gpr::linalg::MpiContext::world();
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double big = std::numeric_limits<double>::max();
    gpr::linalg::ExactAccumulator<1> terms[2];
    gpr::linalg::ExactAccumulator<2> dot;
    gpr::linalg::ExactSum triple;
    if (world.rank == 0) {
        terms[0].add(big);
        terms[1].add(-big);
        dot.addSquare(big);
        dot.addProduct(tiny, 0.5);
        triple.add(1.0);
        triple.add(0x1p-53);
        triple.addTripleProduct(tiny, tiny, 2.0 * tiny);
    }
    terms[0].add(tiny);
    terms[1].add(-tiny);
    if (world.rank == world.nprocs - 1) {
        terms[0].add(-big);
        terms[1].add(big);
        dot.addSquare(big, true);
        dot.addProduct(tiny, tiny);
        triple.addTripleProduct(-tiny, tiny, tiny);
    }
    gpr::linalg::exact_sum_bcast(terms, 2, world);
    gpr::linalg::exact_sum_bcast(&dot, 1, world);
    gpr::linalg::exact_sum_bcast(&triple, 1, world);
    EXPECT_EQ(terms[0].value(), world.nprocs * tiny);
    EXPECT_EQ(terms[1].value(), -world.nprocs * tiny);
    EXPECT_EQ(dot.value(), tiny);
    EXPECT_EQ(triple.value(), 0x1.0000000000001p0);
}

TEST(MpiCommunicatorTest, AShortFinalPanelUsesOnlyItsOwnReductionWords)
{
    initializeMpi();
    const auto world = gpr::linalg::MpiContext::world();
    std::vector<gpr::linalg::ExactAccumulator<1>> sums(4097);
    sums.front().add(std::numeric_limits<double>::infinity());
    for (std::size_t i = 1; i < sums.size(); ++i)
        sums[i].add(static_cast<double>(i) + world.rank);
    gpr::linalg::exact_sum_bcast(sums.data(), sums.size(), world);
    EXPECT_EQ(sums.front().value(), std::numeric_limits<double>::infinity());
    const double ranks = world.nprocs;
    for (std::size_t i = 1; i < sums.size(); ++i)
        EXPECT_EQ(sums[i].value(), ranks * (i + (ranks - 1) * 0.5));
}

TEST(MpiCommunicatorTest, TrainingCovariancePreservesCollectiveAndLocalModes)
{
    initializeMpi();
    auto world = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_WORLD);
    auto self = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_SELF);
    const gpr::AtomsConfiguration conf = hydrogenPair();
    const PairRows rows(4);
    const auto& [packed, indices] = rows;
    gpr::GaussianProcessRegression serial(self);
    gpr::GaussianProcessRegression collective(world);
    configureKernel(serial, conf);
    configureKernel(collective, conf);
    gpr::TrainingKernelGeometry geometry;
    ASSERT_TRUE(
        serial.prepareTrainingKernelGeometry(packed, indices, geometry));
    ASSERT_TRUE(geometry.pair_local.valid);
    gpr::EigenMatrix expected, actual;
    ASSERT_TRUE(serial.evaluateTrainingCovarianceMatrixFromGeometry(
        geometry, packed, indices, expected, true));
    ASSERT_TRUE(collective.evaluateTrainingCovarianceMatrixFromGeometry(
        geometry, packed, indices, actual, false));
    EXPECT_TRUE((actual.array() == expected.array()).all());
    // Only rank zero enters the local call, despite owning a world context.
    if (world->view().rank == 0) {
        ASSERT_TRUE(collective.evaluateTrainingCovarianceMatrixFromGeometry(
            geometry, packed, indices, actual, true));
        EXPECT_TRUE((actual.array() == expected.array()).all());
    }
}

TEST(MpiCommunicatorTest, RankLocalEvaluationNeedsNoOtherRank)
{
    // The ranks share particles, grid points and samples among themselves, so
    // one of them can have an evaluation that no other rank makes.
    initializeMpi();
    auto world = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_WORLD);
    auto self = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_SELF);
    const gpr::AtomsConfiguration conf = hydrogenPair();
    const PairRows fit(4), other(3);
    const Eigen::VectorXd targets =
        Eigen::VectorXd::LinSpaced(fit.packed.rows(), -0.4, 0.7);
    // The kernel does not see a rigid motion of the pair, so only the noise
    // makes the covariance positive definite.
    const auto configure = [&conf](gpr::GaussianProcessRegression& model) {
        configureKernel(model, conf);
        model.getLikGaussian().setSigma2(1.0e-2);
    };

    gpr::GaussianProcessRegression serial(self);
    configure(serial);
    const Eigen::VectorXd theta =
        serial.getSexpAtCovarianceFunction().combineParameters();
    gpr::EigenMatrix fit_covariance, other_covariance;
    serial.evaluateTrainingCovarianceMatrix(fit.packed, fit.indices,
                                            fit_covariance);
    serial.evaluateTrainingCovarianceMatrix(other.packed, other.indices,
                                            other_covariance);
    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient expected(energy, gradient);
    serial.evaluateEnergyAndGradientLocal(theta, fit.packed, fit.indices,
                                          targets, expected);
    ASSERT_TRUE(std::isfinite(energy));
    ASSERT_EQ(gradient.size(), theta.size());

    // In the first round there is no process grid yet. In the second one the
    // ranks hold the geometry of the fit.
    gpr::GaussianProcessRegression model(world);
    configure(model);
    gpr::EigenMatrix actual;
    for (int round = 0; round < 2; ++round) {
        SCOPED_TRACE(round);
        if (world->view().rank == 0) {
            model.evaluateTrainingCovarianceMatrix(other.packed, other.indices,
                                                   actual,
                                                   /*serial_per_rank=*/true);
            EXPECT_TRUE(actual == other_covariance);
            double local_energy = 0.0;
            Eigen::VectorXd local_gradient;
            gpr::EnergyAndGradient local(local_energy, local_gradient);
            model.evaluateEnergyAndGradientLocal(theta, fit.packed, fit.indices,
                                                 targets, local);
            EXPECT_EQ(local_energy, energy);
            EXPECT_TRUE(local_gradient == gradient);
        }
        model.evaluateTrainingCovarianceMatrix(fit.packed, fit.indices, actual);
        EXPECT_TRUE(actual == fit_covariance);
    }
}

TEST(MpiCommunicatorTest, NativeLifetimePermitsFunneledWorkers)
{
    initializeMpi();
    int provided = MPI_THREAD_SINGLE;
    ASSERT_EQ(MPI_Query_thread(&provided), MPI_SUCCESS);
    EXPECT_GE(provided, MPI_THREAD_FUNNELED);
    int main_thread = 0;
    ASSERT_EQ(MPI_Is_thread_main(&main_thread), MPI_SUCCESS);
    EXPECT_EQ(main_thread, 1);
}

TEST(MpiCommunicatorTest, RejectsNullOwnership)
{
    initializeMpi();
    EXPECT_THROW(gpr::linalg::MpiCommunicator{MPI_COMM_NULL},
                 std::invalid_argument);
}

TEST(MpiCommunicatorTest, DuplicateUsesIndependentCommunicationSpace)
{
    initializeMpi();
    gpr::linalg::MpiCommunicator communication(MPI_COMM_WORLD);
    int comparison = MPI_UNEQUAL;
    ASSERT_EQ(MPI_Comm_compare(MPI_COMM_WORLD, communication.view().comm,
                               &comparison),
              MPI_SUCCESS);
    EXPECT_EQ(comparison, MPI_CONGRUENT);
}

TEST(MpiCommunicatorTest, BandSketchEntersEveryCollectiveProbeInOrder)
{
    initializeMpi();
    const auto world = gpr::linalg::MpiContext::world();
    gpr::neb::detail::GlobalLBFGSOptions options;
    options.sketch_h0_rank = 3;
    gpr::neb::detail::GlobalLBFGSOptimizer optimizer(options);
    std::vector<Eigen::VectorXd> probes;
    optimizer.rebuildSketchedH0(
        [&](const Eigen::VectorXd& v) {
            probes.push_back(v);
            if (probes.size() == 1) optimizer.reset();
            return v;
        },
        7);
    int least = static_cast<int>(probes.size());
    MPI_Allreduce(MPI_IN_PLACE, &least, 1, MPI_INT, MPI_MIN, world.comm);
    ASSERT_EQ(least, options.sketch_h0_rank);
    EXPECT_EQ(probes.size(), 3u);
    for (int i = 0; i < least; ++i) {
        Eigen::VectorXd root = probes[i];
        MPI_Bcast(root.data(), 7, MPI_DOUBLE, 0, world.comm);
        EXPECT_TRUE((root.array() == probes[i].array()).all());
    }
}

TEST(MpiCommunicatorTest, SketchSharesProductsAndErrorsWithinTheFittingGroup)
{
    initializeMpi();
    const auto world = gpr::linalg::MpiContext::world();
    const int color = world.rank % 2;
    MPI_Comm split = MPI_COMM_NULL;
    ASSERT_EQ(MPI_Comm_split(world.comm, color, -world.rank, &split),
              MPI_SUCCESS);
    const gpr::linalg::MpiCommunicator group(split);
    ASSERT_EQ(MPI_Comm_free(&split), MPI_SUCCESS);
    const auto view = group.view();
    // Unequal ranks of the two sketches expose a collective on world.
    const int width = color == 0 ? 1 : 3;
    gpr::optim::SketchedHessianH0 sketch(7, width, 3);
    const auto reference = [](const Eigen::VectorXd& v) {
        return (2.0 * v).eval();
    };
    int calls = 0;
    sketch.rebuild(
        [&](const Eigen::VectorXd& v) {
            ++calls;
            return reference(v);
        },
        view);
    EXPECT_EQ(calls, (width + view.nprocs - 1 - view.rank) / view.nprocs);
    const Eigen::VectorXd q = Eigen::VectorXd::LinSpaced(7, 0.5, 3.0);
    const auto actual = sketch.apply(q, 0.25);
    sketch.rebuild(reference, gpr::linalg::MpiContext::local());
    EXPECT_TRUE((actual.array() == sketch.apply(q, 0.25).array()).all());

    const auto asymmetric = [&](const Eigen::VectorXd& v) {
        if (view.rank == 0) throw std::runtime_error("failed product");
        return reference(v);
    };
    EXPECT_THROW(sketch.rebuild(asymmetric, view), std::runtime_error);
    EXPECT_FALSE(sketch.ready());
    sketch.rebuild(reference, view);
    EXPECT_TRUE(sketch.ready());
    EXPECT_TRUE((actual.array() == sketch.apply(q, 0.25).array()).all());
}

TEST(MpiCommunicatorTest, SharedOwnershipKeepsSplitProbeGroupsIndependent)
{
    initializeMpi();
    const auto world = gpr::linalg::MpiContext::world();
    const int color = world.rank % 2;
    MPI_Comm split = MPI_COMM_NULL;
    ASSERT_EQ(MPI_Comm_split(world.comm, color, -world.rank, &split),
              MPI_SUCCESS);
    auto communication = std::make_shared<gpr::linalg::MpiCommunicator>(split);
    std::shared_ptr<const gpr::linalg::MpiCommunicator> participant =
        communication;
    ASSERT_EQ(MPI_Comm_free(&split), MPI_SUCCESS);
    communication.reset();

    const auto view = participant->view();
    EXPECT_EQ(view.nprocs, (world.nprocs + 1 - color) / 2);
    const int count = 11 + color;
    int calls = 0;
    const auto values = gpr::linalg::ProbeExecutor{}.run(
        count,
        [&](int index) {
            ++calls;
            return 100.0 * color + index;
        },
        gpr::linalg::KernelInverse::Kind::RankLocal, view);
    ASSERT_EQ(values.size(), count);
    for (int index = 0; index < count; ++index)
        EXPECT_DOUBLE_EQ(values(index), 100.0 * color + index);
    EXPECT_EQ(calls, (count + view.nprocs - 1 - view.rank) / view.nprocs);
}

TEST(MpiCommunicatorTest, EnvironmentDerivativesUseOnlyTheirFittingGroup)
{
    initializeMpi();
    const auto world = gpr::linalg::MpiContext::world();
    const int color = world.rank % 2;
    MPI_Comm split = MPI_COMM_NULL;
    ASSERT_EQ(MPI_Comm_split(world.comm, color, -world.rank, &split),
              MPI_SUCCESS);
    gpr::linalg::MpiCommunicator communication(split);
    ASSERT_EQ(MPI_Comm_free(&split), MPI_SUCCESS);
    using Kernel = gpr::SpeciesEnvironmentKernel;
    std::vector<gpr::AtomicEnvironments> environments;
    for (int row = 0; row < 3 + color; ++row) {
        gpr::AtomicEnvironments environment;
        environment.atomic_numbers = {1, 8};
        environment.values.resize(2, 4);
        for (Eigen::Index entry = 0; entry < environment.values.size(); ++entry)
            environment.values.data()[entry] =
                std::sin(0.1 * (entry + 1) * (row + 1));
        for (int atom = 0; atom < 2; ++atom) {
            Eigen::MatrixXd jacobian(4 + color, 4);
            for (Eigen::Index entry = 0; entry < jacobian.size(); ++entry)
                jacobian.data()[entry] =
                    std::cos(0.2 * (entry + 1) * (atom + row + 1));
            environment.jacobians.push_back(std::move(jacobian));
        }
        environments.push_back(std::move(environment));
    }
    // Process groups fit different data and perform different numbers of
    // trials. Each collective tensor equals the local scalar assembly.
    for (int trial = 0; trial < 2 + color; ++trial) {
        const Kernel::LengthScales lengths{{1, 0.7 + 0.1 * trial}, {8, 1.2}};
        const auto expected = Kernel::jointWithLogLengthDerivatives(
            environments, lengths, 1.7, {1, 8});
        const auto actual = Kernel::jointWithLogLengthDerivatives(
            environments, lengths, 1.7, {1, 8}, communication.view());
        ASSERT_EQ(actual.size(), expected.size());
        for (std::size_t channel = 0; channel < actual.size(); ++channel)
            EXPECT_TRUE(
                (actual[channel].array() == expected[channel].array()).all());
        const gpr::linalg::LocalExecutor execution(
            gpr::linalg::LocalExecutor::parallelAvailable() ? 2 : 1);
        const auto hybrid = Kernel::jointWithLogLengthDerivatives(
            environments, lengths, 1.7, {1, 8}, communication.view(),
            execution);
        ASSERT_EQ(hybrid.size(), expected.size());
        for (std::size_t channel = 0; channel < hybrid.size(); ++channel)
            EXPECT_TRUE(
                (hybrid[channel].array() == expected[channel].array()).all());
    }
}
#endif

#ifdef GPR_LINALG_SCALAPACK
TEST(MpiCommunicatorTest, RankLocalCallerLeavesTheSharedGeometryInPlace)
{
    initializeMpi();
    auto world = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_WORLD);
    const PairRows fit(4), other(3);
    gpr::GaussianProcessRegression model(world);
    configureKernel(model, hydrogenPair());
    const auto* shared = model.fitGeometryFor(fit.packed, fit.indices);
    ASSERT_NE(shared, nullptr);
    if (world->view().rank == 0) {
        EXPECT_EQ(model.fitGeometryFor(fit.packed, fit.indices,
                                       /*rank_local=*/true),
                  shared);
        const auto* own = model.fitGeometryFor(other.packed, other.indices,
                                               /*rank_local=*/true);
        ASSERT_NE(own, nullptr);
        EXPECT_EQ(own->n, other.packed.rows());
        if (world->view().nprocs > 1) {
            EXPECT_NE(own, shared);
            EXPECT_EQ(model.fitGeometryFor(other.packed, other.indices,
                                           /*rank_local=*/true),
                      own);
            EXPECT_EQ(model.fitGeometryBuildsForTesting(), 2u);
        }
    }
    if (world->view().nprocs > 1) {
        // Every rank still finds the first entry, and none builds again.
        const std::size_t builds = model.fitGeometryBuildsForTesting();
        EXPECT_EQ(model.fitGeometryFor(fit.packed, fit.indices), shared);
        EXPECT_EQ(model.fitGeometryBuildsForTesting(), builds);
    }
}

TEST(MpiCommunicatorTest,
     AdditivePairFitsShareTheirGroupAndContractEachPairOnce)
{
    initializeMpi();
    const auto world = gpr::linalg::MpiContext::world();
    const int color = world.rank % 2;
    MPI_Comm split = MPI_COMM_NULL;
    ASSERT_EQ(MPI_Comm_split(world.comm, color, -world.rank, &split),
              MPI_SUCCESS);
    gpr::linalg::MpiCommunicator group(split);
    ASSERT_EQ(MPI_Comm_free(&split), MPI_SUCCESS);
    gpr::AtomsConfiguration conf;
    conf.atoms_mov.type.resize(1, 3);
    conf.atoms_mov.type << 0, 0, 1;
    conf.atomicNrs.resize(1, 4);
    conf.atomicNrs << 6, 6, 1, 1;
    conf.atoms_froz_active.type.resize(1, 1);
    conf.atoms_froz_active.type << 1;
    conf.atoms_froz_active.positions.resize(1, 3);
    conf.atoms_froz_active.positions << 2.0, 1.5, -0.3;
    conf.pairtype.resize(2, 2);
    conf.pairtype << 0, 1, 1, 2;
    conf.n_pt = 3;
    Eigen::VectorXd lengths(3);
    lengths << 0.3, 0.45, 0.6;
    using Kernel = gpr::AdditivePairKernel;
    const Kernel kernel(conf, lengths, 0.8);
    const std::vector<Eigen::Index> types{2, 0};
    const int maximum = gpr::linalg::LocalExecutor::parallelAvailable() ? 4 : 1;
    for (int trial = 0; trial < 2 + color; ++trial) {
        Eigen::MatrixXd positions(1 + color + trial, 9);
        for (Eigen::Index row = 0; row < positions.rows(); ++row) {
            positions.row(row) << 0, 0, 0, 1.1, 0.2, 0, 0.3, 1.4, 0.5;
            for (Eigen::Index column = 0; column < positions.cols(); ++column)
                positions(row, column) +=
                    0.1 * std::sin(0.3 * (row + 1) * (column + 1));
        }
        const auto features = kernel.rowFeatures(positions);
        const auto expected = Kernel::jointWithLogLengthDerivatives(
            features, kernel.pairs(), 9, lengths, 0.8, types);
        Eigen::MatrixXd weight(expected.front().rows(),
                               expected.front().cols());
        for (Eigen::Index i = 0; i < weight.rows(); ++i)
            for (Eigen::Index j = 0; j < weight.cols(); ++j)
                weight(i, j) = std::sin(0.3 * i + 0.7 * j);
        const auto expected_products =
            Kernel::contractJointLogLengthDerivatives(
                features, kernel.pairs(), 9, lengths, 0.8, types, weight);
        for (int workers = 1; workers <= maximum; ++workers) {
            const gpr::linalg::LocalExecutor execution(workers);
            const auto actual = Kernel::jointWithLogLengthDerivatives(
                features, kernel.pairs(), 9, lengths, 0.8, types, group.view(),
                execution);
            ASSERT_EQ(actual.size(), expected.size());
            for (std::size_t channel = 0; channel < actual.size(); ++channel)
                EXPECT_TRUE(
                    (actual[channel].array() == expected[channel].array())
                        .all());
            const auto before = gpr::PhaseTimers::pair_contraction_tiles.load();
            const auto products = Kernel::contractJointLogLengthDerivatives(
                features, kernel.pairs(), 9, lengths, 0.8, types, weight,
                group.view(), execution);
            EXPECT_TRUE((products.array() == expected_products.array()).all());
            const unsigned long long local_tiles =
                gpr::PhaseTimers::pair_contraction_tiles.load() - before;
            unsigned long long total_tiles = 0;
            ASSERT_EQ(MPI_Allreduce(&local_tiles, &total_tiles, 1,
                                    MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                                    group.view().comm),
                      MPI_SUCCESS);
            EXPECT_EQ(total_tiles,
                      positions.rows() * (positions.rows() + 1) / 2);
        }
    }
}

TEST(MpiCommunicatorTest, ActivePairWorkersPreserveTheirFittingGroup)
{
    initializeMpi();
    using gpr::linalg::LocalExecutor;
    struct RestoreThreads {
        int original = LocalExecutor().concurrency();
        ~RestoreThreads()
        {
            gpr::linalg::configureKernelThreads(original);
        }
    } restore;
    const auto world = gpr::linalg::MpiContext::world();
    const int color = world.rank % 2;
    MPI_Comm split = MPI_COMM_NULL;
    ASSERT_EQ(MPI_Comm_split(world.comm, color, -world.rank, &split),
              MPI_SUCCESS);
    auto group = std::make_shared<gpr::linalg::MpiCommunicator>(split);
    ASSERT_EQ(MPI_Comm_free(&split), MPI_SUCCESS);
    auto self = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_SELF);
    gpr::AtomsConfiguration conf;
    conf.positions.resize(1, 6);
    conf.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    conf.is_frozen.setZero(1, 2);
    conf.id.resize(1, 2);
    conf.id << 0, 1;
    conf.atomicNrs.setConstant(1, 2, 1);
    conf.type.setZero(1, 2);
    conf.atoms_mov.resize(2);
    conf.atoms_mov.type.setZero(1, 2);
    conf.atoms_mov.positions = conf.positions;
    conf.pairtype.setZero(1, 1);
    conf.n_pt = 1;
    const auto configure = [&](gpr::GaussianProcessRegression& model) {
        gpr::InputParameters parameters;
        parameters.report_level.value = 0;
        model.initialize(parameters, conf);
        auto& kernel = model.getSexpAtCovarianceFunction();
        kernel.getLengthScaleRef().resize(1, 1);
        kernel.setLengthScale(0.7);
        kernel.setMagnSigma2(1.7);
        kernel.setConfInfo(conf);
    };
    gpr::Coord positions = gpr::Coord::Zero(3 + color, 6);
    for (Eigen::Index row = 0; row < positions.rows(); ++row)
        positions(row, 3) = 0.9 + 0.1 * row;
    gpr::EigenMatrix packed;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        positions, packed, indices);
    gpr::linalg::configureKernelThreads(1);
    gpr::GaussianProcessRegression serial(self);
    configure(serial);
    gpr::TrainingKernelGeometry geometry;
    ASSERT_TRUE(
        serial.prepareTrainingKernelGeometry(packed, indices, geometry));
    Eigen::VectorXd theta(2);
    theta << std::log(1.7), std::log(0.7);
    gpr::EigenMatrix expected;
    std::vector<gpr::EigenMatrix> expected_derivatives;
    ASSERT_TRUE(serial.evaluateActiveCovarianceFromGeometry(
        geometry, indices, theta, {true}, expected, true,
        &expected_derivatives));
    const int maximum = LocalExecutor::parallelAvailable() ? 4 : 1;
    for (int workers = 1; workers <= maximum; ++workers) {
        gpr::linalg::configureKernelThreads(workers);
        gpr::GaussianProcessRegression distributed(group);
        configure(distributed);
        for (int trial = 0; trial < 2 + color; ++trial) {
            gpr::EigenMatrix actual;
            std::vector<gpr::EigenMatrix> derivatives;
            ASSERT_TRUE(distributed.evaluateActiveCovarianceFromGeometry(
                geometry, indices, theta, {true}, actual, false, &derivatives));
            EXPECT_TRUE((actual.array() == expected.array()).all());
            ASSERT_EQ(derivatives.size(), expected_derivatives.size());
            for (std::size_t index = 0; index < derivatives.size(); ++index)
                EXPECT_TRUE((derivatives[index].array() ==
                             expected_derivatives[index].array())
                                .all());
        }
        auto invalid = geometry;
        const auto context = group->view();
        const std::size_t block = context.nprocs == 1 ? 1 : context.nprocs - 1;
        ASSERT_GT(invalid.blocks.size(), block);
        if (context.rank == context.nprocs - 1)
            invalid.blocks[block].geometry.valid = false;
        gpr::EigenMatrix rejected;
        EXPECT_FALSE(distributed.evaluateActiveCovarianceFromGeometry(
            invalid, indices, theta, {true}, rejected, false));
        EXPECT_EQ(rejected.size(), 0);
    }
}

TEST(MpiCommunicatorTest, ChartCandidatesShareAssemblyAcrossTheirFittingGroup)
{
    initializeMpi();
    using Kernel = gpr::ManifoldEnergyForceKernel;
    using gpr::linalg::LocalExecutor;
    const auto world = gpr::linalg::MpiContext::world();
    const int color = world.rank % 2;
    MPI_Comm split = MPI_COMM_NULL;
    ASSERT_EQ(MPI_Comm_split(world.comm, color, -world.rank, &split),
              MPI_SUCCESS);
    gpr::linalg::MpiCommunicator group(split);
    ASSERT_EQ(MPI_Comm_free(&split), MPI_SUCCESS);
    Eigen::MatrixXd constraints(3, 6);
    constraints.leftCols(3).setIdentity();
    constraints.rightCols(3).setIdentity();
    Eigen::VectorXd anchor(6);
    anchor << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    const auto chart = std::make_shared<gpr::geometry::AffineCoordinateChart>(
        anchor, constraints);
    Kernel kernel(chart, 1.3 + color, 0.8);
    const int maximum = LocalExecutor::parallelAvailable() ? 4 : 1;
    for (const Eigen::Index count: {Eigen::Index{1}, Eigen::Index{3 + color}}) {
        Eigen::MatrixXd positions = anchor.transpose().replicate(count, 1);
        for (Eigen::Index row = 0; row < count; ++row) {
            positions(row, 3) += 0.1 * row;
            positions(row, 4) += 0.07 * row;
        }
        for (const auto mode: {Kernel::Derivative::Value,
                               Kernel::Derivative::LogMagnitudeVariance,
                               Kernel::Derivative::LogLengthScale,
                               Kernel::Derivative::LogLengthScale2}) {
            kernel.setDerivative(mode);
            const auto expected =
                kernel.jointEnergyGradientCovariance(positions);
            for (int workers = 1; workers <= maximum; ++workers) {
                gpr::PhaseTimers::chart_assembly_tiles.store(
                    0, std::memory_order_relaxed);
                const auto actual = kernel.jointEnergyGradientCovariance(
                    positions, group.view(), LocalExecutor(workers));
                EXPECT_TRUE((actual.array() == expected.array()).all());
                double global_tiles =
                    gpr::PhaseTimers::chart_assembly_tiles.load(
                        std::memory_order_relaxed);
                ASSERT_EQ(MPI_Allreduce(MPI_IN_PLACE, &global_tiles, 1,
                                        MPI_DOUBLE, MPI_SUM, group.view().comm),
                          MPI_SUCCESS);
                EXPECT_EQ(global_tiles, count * count);
            }
        }
    }
    Eigen::MatrixXd invalid = anchor.transpose();
    if (group.view().rank == group.view().nprocs - 1)
        invalid(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)kernel.jointEnergyGradientCovariance(
                     invalid, group.view(), LocalExecutor(maximum)),
                 std::exception);
}

TEST(MpiCommunicatorTest, FactoredChartContractionsPreserveSplitGroupOwnership)
{
    initializeMpi();
    using Kernel = gpr::ManifoldEnergyForceKernel;
    using gpr::linalg::LocalExecutor;
    const auto world = gpr::linalg::MpiContext::world();
    const int color = world.rank % 2;
    MPI_Comm split = MPI_COMM_NULL;
    ASSERT_EQ(MPI_Comm_split(world.comm, color, -world.rank, &split),
              MPI_SUCCESS);
    gpr::linalg::MpiCommunicator group(split);
    ASSERT_EQ(MPI_Comm_free(&split), MPI_SUCCESS);
    const auto context = group.view();
    Eigen::MatrixXd constraints(3, 6);
    constraints.leftCols(3).setIdentity();
    constraints.rightCols(3).setIdentity();
    Eigen::VectorXd anchor(6);
    anchor << 0, 0, 0, 1, 0, 0;
    const auto chart = std::make_shared<gpr::geometry::AffineCoordinateChart>(
        anchor, constraints);
    Kernel kernel(chart, 1.3 + color, 0.8);
    const int maximum = LocalExecutor::parallelAvailable() ? 3 : 1;
    for (const Eigen::Index rows: {Eigen::Index{1}, Eigen::Index{35 + color}}) {
        Eigen::MatrixXd positions = anchor.transpose().replicate(rows, 1);
        for (Eigen::Index row = 0; row < rows; ++row) {
            positions(row, 3) += 0.013 * row;
            positions(row, 4) -= 0.021 * row;
        }
        const auto factor = [&](double shift, Eigen::Index first,
                                Eigen::Index count) {
            Eigen::MatrixXd block(count * 7, 5 + color);
            for (Eigen::Index column = 0; column < block.cols(); ++column)
                for (Eigen::Index channel = 0; channel < 7; ++channel)
                    for (Eigen::Index row = 0; row < count; ++row)
                        block(channel * count + row, column) =
                            std::sin(0.1 * (channel * rows + first + row) -
                                     0.3 * column + shift);
            return block;
        };
        const auto left = [&](Eigen::Index first, Eigen::Index count) {
            return factor(0.2, first, count);
        };
        const auto right = [&](Eigen::Index first, Eigen::Index count) {
            return factor(0.7, first, count);
        };
        const auto expected = kernel.contractJointLogHyperparameterDerivatives(
            positions, left, right, gpr::linalg::MpiContext::local(),
            LocalExecutor(1));
        for (int workers = 1; workers <= maximum; ++workers)
            for (int trial = 0; trial < 2 + color; ++trial) {
                gpr::PhaseTimers::chart_assembly_tiles.store(
                    0, std::memory_order_relaxed);
                Eigen::Index calls = 0;
                const auto counted = [&](Eigen::Index first,
                                         Eigen::Index count) {
                    EXPECT_EQ(count, 1);
                    ++calls;
                    return left(first, count);
                };
                const auto actual =
                    kernel.contractJointLogHyperparameterDerivatives(
                        positions, counted, right, context,
                        LocalExecutor(workers));
                EXPECT_DOUBLE_EQ(actual(0), expected(0));
                EXPECT_DOUBLE_EQ(actual(1), expected(1));
                EXPECT_EQ(calls, rows * (context.rank + 1) / context.nprocs -
                                     rows * context.rank / context.nprocs);
                double tiles = gpr::PhaseTimers::chart_assembly_tiles.load(
                    std::memory_order_relaxed);
                ASSERT_EQ(MPI_Allreduce(MPI_IN_PLACE, &tiles, 1, MPI_DOUBLE,
                                        MPI_SUM, context.comm),
                          MPI_SUCCESS);
                EXPECT_EQ(tiles, rows * rows);
            }
        const auto failing = [&](Eigen::Index first, Eigen::Index count) {
            if (context.rank == context.nprocs - 1)
                throw std::runtime_error("factor construction failed");
            return left(first, count);
        };
        EXPECT_THROW(kernel.contractJointLogHyperparameterDerivatives(
                         positions, failing, right, context, LocalExecutor(1)),
                     std::exception);
        const auto malformed = [&](Eigen::Index first, Eigen::Index count) {
            Eigen::MatrixXd block = right(first, count);
            if (context.rank == context.nprocs - 1)
                block.conservativeResize(block.rows(), block.cols() + 1);
            return block;
        };
        EXPECT_THROW(kernel.contractJointLogHyperparameterDerivatives(
                         positions, left, malformed, context, LocalExecutor(1)),
                     std::exception);
        Eigen::Index empty_calls = 0;
        const auto empty = [&](Eigen::Index first, Eigen::Index count) {
            ++empty_calls;
            return left(first, count);
        };
        EXPECT_EQ(
            kernel.contractJointLogHyperparameterDerivatives(
                Eigen::MatrixXd(0, 6), empty, empty, context, LocalExecutor(1)),
            Eigen::Vector2d::Zero());
        EXPECT_EQ(empty_calls, 0);
    }
}

TEST(MpiCommunicatorTest, FactoredChartTypeFailuresAreCollective)
{
    initializeMpi();
    using Kernel = gpr::ManifoldEnergyForceKernel;
    const auto world = gpr::linalg::MpiContext::world();
    MPI_Comm split = MPI_COMM_NULL;
    ASSERT_EQ(MPI_Comm_split(world.comm, world.rank % 2, -world.rank, &split),
              MPI_SUCCESS);
    gpr::linalg::MpiCommunicator group(split);
    ASSERT_EQ(MPI_Comm_free(&split), MPI_SUCCESS);
    const auto context = group.view();
    Eigen::VectorXd anchor(6);
    anchor << 0, 0, 0, 1, 0, 0;
    std::shared_ptr<const gpr::geometry::CoordinateChart> chart =
        std::make_shared<gpr::geometry::AffineCoordinateChart>(
            anchor, Eigen::MatrixXd(0, 6));
    if (context.rank == context.nprocs - 1) {
        auto internals = std::make_shared<gpr::geometry::InternalCoordinateSet>(
            2, std::vector<char>{},
            std::vector<gpr::geometry::PrimitiveInternal>{
                gpr::geometry::PrimitiveInternal::bond(0, 1)});
        chart = std::make_shared<gpr::geometry::InternalCoordinateChart>(
            internals, anchor);
    }
    Kernel kernel(chart, 1.3, 0.8);
    const auto factors = [](Eigen::Index, Eigen::Index count) {
        return Eigen::MatrixXd::Ones(count * 7, 2).eval();
    };
    EXPECT_THROW(kernel.contractJointLogHyperparameterDerivatives(
                     anchor.transpose(), factors, factors, context,
                     gpr::linalg::LocalExecutor(1)),
                 std::exception);
}

TEST(MpiCommunicatorTest,
     ActiveContractionsKeepSplitGroupsAndWorkersIndependent)
{
    initializeMpi();
    using gpr::linalg::LocalExecutor;
    struct RestoreThreads {
        int original = LocalExecutor().concurrency();
        ~RestoreThreads()
        {
            gpr::linalg::configureKernelThreads(original);
        }
    } restore;
    const auto world = gpr::linalg::MpiContext::world();
    const int color = world.rank % 2;
    MPI_Comm split = MPI_COMM_NULL;
    ASSERT_EQ(MPI_Comm_split(world.comm, color, -world.rank, &split),
              MPI_SUCCESS);
    auto group = std::make_shared<gpr::linalg::MpiCommunicator>(split);
    ASSERT_EQ(MPI_Comm_free(&split), MPI_SUCCESS);
    auto self = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_SELF);
    gpr::AtomsConfiguration conf;
    conf.positions.resize(1, 6);
    conf.positions << 0, 0, 0, 1, 0, 0;
    conf.is_frozen.setZero(1, 2);
    conf.id.resize(1, 2);
    conf.id << 0, 1;
    conf.atomicNrs.setConstant(1, 2, 1);
    conf.type.setZero(1, 2);
    conf.atoms_mov.resize(2);
    conf.atoms_mov.type.setZero(1, 2);
    conf.atoms_mov.positions = conf.positions;
    conf.pairtype.setZero(1, 1);
    conf.n_pt = 1;
    const auto configure = [&](gpr::GaussianProcessRegression& model) {
        gpr::InputParameters parameters;
        parameters.report_level.value = 0;
        model.initialize(parameters, conf);
        model.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(
            1, 1, 0.7);
        model.getSexpAtCovarianceFunction().setConfInfo(conf);
    };
    gpr::Coord positions = gpr::Coord::Zero(3 + color, 6);
    for (Eigen::Index i = 0; i < positions.rows(); ++i)
        positions(i, 3) = 0.9 + 0.1 * i;
    gpr::EigenMatrix packed;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        positions, packed, indices);
    gpr::linalg::configureKernelThreads(1);
    gpr::GaussianProcessRegression serial(self);
    configure(serial);
    gpr::TrainingKernelGeometry geometry;
    ASSERT_TRUE(
        serial.prepareTrainingKernelGeometry(packed, indices, geometry));
    Eigen::VectorXd theta(2);
    theta << std::log(1.7), std::log(0.7);
    gpr::EigenMatrix weight(packed.rows(), packed.rows());
    for (Eigen::Index i = 0; i < weight.rows(); ++i)
        for (Eigen::Index j = 0; j < weight.cols(); ++j)
            weight(i, j) = std::sin(0.3 * i + 0.7 * j);
    Eigen::VectorXd expected;
    ASSERT_TRUE(serial.contractActiveCovarianceDerivatives(
        geometry, indices, theta, {true}, weight, {1}, expected, true));
    const int maximum = LocalExecutor::parallelAvailable() ? 4 : 1;
    for (int workers = 1; workers <= maximum; ++workers) {
        gpr::linalg::configureKernelThreads(workers);
        gpr::GaussianProcessRegression model(group);
        configure(model);
        for (int trial = 0; trial < 2 + color; ++trial) {
            Eigen::VectorXd actual;
            const auto before = gpr::PhaseTimers::pair_contraction_tiles.load();
            ASSERT_TRUE(model.contractActiveCovarianceDerivatives(
                geometry, indices, theta, {true}, weight, {1}, actual));
            ASSERT_EQ(actual.size(), expected.size());
            EXPECT_TRUE((actual.array() == expected.array()).all());
            const unsigned long long local_tiles =
                gpr::PhaseTimers::pair_contraction_tiles.load() - before;
            unsigned long long total_tiles = 0;
            ASSERT_EQ(MPI_Allreduce(&local_tiles, &total_tiles, 1,
                                    MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                                    group->view().comm),
                      MPI_SUCCESS);
            EXPECT_EQ(total_tiles,
                      positions.rows() * (positions.rows() + 1) / 2);
        }
    }
}

TEST(MpiCommunicatorTest, BlacsHandlePreservesNativeCommunicatorType)
{
    initializeMpi();
    ASSERT_TRUE(gpr::linalg::ScalapackLib::instance().available());
    gpr::linalg::MpiCommunicator communication(MPI_COMM_WORLD);
    const int handle = Csys2blacs_handle(communication.view().comm);
    const MPI_Comm restored = Cblacs2sys_handle(handle);
    EXPECT_EQ(restored, communication.view().comm);
    Cfree_blacs_system_handle(handle);
}

TEST(MpiCommunicatorTest, DistributedFactorsUseTheirOwningSplitGrids)
{
    initializeMpi();
    const auto world = gpr::linalg::MpiContext::world();
    const int color = world.rank % 2;
    MPI_Comm split = MPI_COMM_NULL;
    ASSERT_EQ(MPI_Comm_split(world.comm, color, -world.rank, &split),
              MPI_SUCCESS);
    auto communication = std::make_shared<gpr::linalg::MpiCommunicator>(split);
    ASSERT_EQ(MPI_Comm_free(&split), MPI_SUCCESS);
    auto first_grid =
        std::make_shared<gpr::linalg::DistributedState>(communication);
    auto second_grid =
        std::make_shared<gpr::linalg::DistributedState>(communication);
    first_grid->initialize(16, 1);
    second_grid->initialize(8, communication->view().nprocs);
    EXPECT_EQ(first_grid->world_comm(), second_grid->world_comm());
    EXPECT_NE(first_grid->context(), second_grid->context());

    const int n = 80 + 7 * color;
    const gpr::EigenMatrix first_matrix =
        gpr::EigenMatrix::Identity(n, n) * (2.0 + color) +
        gpr::EigenMatrix::Constant(n, n, 0.02);
    const gpr::EigenMatrix second_matrix =
        gpr::EigenMatrix::Identity(n, n) * (4.0 + color) +
        gpr::EigenMatrix::Constant(n, n, 0.03);
    gpr::linalg::ScalapackPDPotrfInverse first(first_grid), second(second_grid);
    int first_descriptor[9];
    int second_descriptor[9];
    ASSERT_TRUE(first.factorise(
        first_grid->scatter(first_matrix, n, n, first_descriptor),
        first_descriptor, n));
    ASSERT_TRUE(second.factorise(
        second_grid->scatter(second_matrix, n, n, second_descriptor),
        second_descriptor, n));
    const Eigen::VectorXd expected = Eigen::VectorXd::LinSpaced(n, -1.0, 1.0);
    for (int iteration = 0; iteration < 2 + color; ++iteration) {
        EXPECT_LT((first.solve(first_matrix * expected) - expected).norm(),
                  1e-11);
        EXPECT_LT((second.solve(second_matrix * expected) - expected).norm(),
                  1e-11);
    }
    Eigen::LLT<gpr::EigenMatrix> reference(first_matrix);
    EXPECT_NEAR(
        first.log_det(),
        2.0 *
            reference.matrixL().toDenseMatrix().diagonal().array().log().sum(),
        1e-10);
    EXPECT_NEAR(first.trace_inv_times(second_matrix),
                reference.solve(second_matrix).trace(), 1e-10);
    EXPECT_LT((first.solve_mat(first_matrix) - gpr::EigenMatrix::Identity(n, n))
                  .norm(),
              1e-11);

    first_grid->initialize(4, 1);
    EXPECT_THROW((void)first.solve(first_matrix * expected), std::logic_error);
    EXPECT_LT((second.solve(second_matrix * expected) - expected).norm(),
              1e-11);
    second_grid.reset();
    communication.reset();
    EXPECT_LT((second.solve(second_matrix * expected) - expected).norm(),
              1e-11);
}

TEST(MpiCommunicatorTest, BackendOperationsStayOnTheirSelectedProcessGroup)
{
    initializeMpi();
    const auto world = gpr::linalg::MpiContext::world();
    const int color = world.rank % 2;
    MPI_Comm split = MPI_COMM_NULL;
    ASSERT_EQ(MPI_Comm_split(world.comm, color, -world.rank, &split),
              MPI_SUCCESS);
    auto communication = std::make_shared<gpr::linalg::MpiCommunicator>(split);
    ASSERT_EQ(MPI_Comm_free(&split), MPI_SUCCESS);
    gpr::linalg::DistributedState first(communication), second(communication);
    first.initialize(8, 1);
    second.initialize(4, communication->view().nprocs);

    const int n = 20 + 4 * color;
    const gpr::EigenMatrix matrix =
        gpr::EigenMatrix::Identity(n, n) * (2.0 + color) +
        gpr::EigenMatrix::Constant(n, n, 0.02);
    const gpr::EigenMatrix other = 2.0 * matrix;
    const Eigen::LLT<gpr::EigenMatrix> reference(matrix);
    const gpr::EigenMatrix dense_factor = reference.matrixL();
    const gpr::EigenMatrix rhs = gpr::EigenMatrix::Identity(n, n).leftCols(3);
    const Eigen::VectorXd expected = Eigen::VectorXd::LinSpaced(n, -1.0, 1.0);
    gpr::EigenMatrix factor, other_factor;
    ASSERT_TRUE(gpr::linalg::cholesky(matrix, factor, first));
    ASSERT_TRUE(gpr::linalg::cholesky(other, other_factor, second));
    for (int iteration = 0; iteration < 2 + color; ++iteration) {
        const Eigen::VectorXd lower =
            gpr::linalg::forward_solve(factor, matrix * expected, first);
        EXPECT_LT(
            (gpr::linalg::back_solve(factor, lower, first) - expected).norm(),
            1e-11);
        const gpr::EigenMatrix partial =
            gpr::linalg::forward_solve_mat(other_factor, rhs, second);
        EXPECT_LT((gpr::linalg::back_solve_mat(other_factor, partial, second) -
                   0.5 * reference.solve(rhs))
                      .norm(),
                  1e-11);
    }
    EXPECT_NEAR(gpr::linalg::log_det_cholesky(factor, first),
                dense_factor.diagonal().array().log().sum(), 1e-11);
    EXPECT_LT((gpr::linalg::cholesky_inverse(factor, first) -
               reference.solve(gpr::EigenMatrix::Identity(n, n)))
                  .norm(),
              1e-11);
    EXPECT_LT(
        (gpr::linalg::cholesky_inverse_diagonal_distributed(factor, n, first) -
         reference.solve(gpr::EigenMatrix::Identity(n, n)).diagonal())
            .norm(),
        1e-11);
    EXPECT_NEAR(
        gpr::linalg::trace_cholesky_solve_scalapack(factor, other, first),
        2.0 * n, 1e-10);
    EXPECT_LT((gpr::linalg::forward_solve_mat_colwise_squared_norm(factor, rhs,
                                                                   first) -
               dense_factor.triangularView<Eigen::Lower>()
                   .solve(rhs)
                   .colwise()
                   .squaredNorm()
                   .transpose())
                  .norm(),
              1e-11);
    gpr::EigenMatrix product;
    ASSERT_TRUE(gpr::linalg::distributed_gemm_nn(matrix, rhs, product, first));
    EXPECT_LT((product - matrix * rhs).norm(), 1e-11);
}

TEST(MpiCommunicatorTest,
     CalibrationDiagonalPreservesFactorsWithEmptyRowPartitions)
{
    initializeMpi();
    auto communication =
        std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_WORLD);
    gpr::linalg::DistributedState state(communication);
    state.initialize(8, 1);
    for (int order: {1, 3, 33}) {
        const gpr::EigenMatrix covariance =
            0.1 * gpr::EigenMatrix::Identity(order, order) +
            gpr::EigenMatrix::Constant(order, order, 0.2);
        gpr::EigenMatrix factor;
        ASSERT_TRUE(gpr::linalg::cholesky(covariance, factor, state));
        const std::size_t count =
            static_cast<std::size_t>(state.local_rows(order)) *
            state.local_cols(order);
        std::vector<double> retained(count);
        if (count > 0) std::copy_n(state.cached_L(), count, retained.data());
        const auto diagonal =
            gpr::linalg::cholesky_inverse_diagonal_distributed(factor, order,
                                                               state);
        const auto reference =
            covariance.llt()
                .solve(gpr::EigenMatrix::Identity(order, order))
                .eval();
        ASSERT_EQ(diagonal.size(), order);
        EXPECT_LT((diagonal - reference.diagonal()).norm(), 1e-11);
        if (count > 0)
            EXPECT_TRUE(
                std::equal(retained.begin(), retained.end(), state.cached_L()));
        const auto ones = Eigen::VectorXd::Ones(order).eval();
        const auto solved = gpr::linalg::back_solve(
            factor,
            gpr::linalg::forward_solve(factor, covariance * ones, state),
            state);
        EXPECT_LT((solved - ones).norm(), 1e-11);
    }
}

TEST(MpiCommunicatorTest, RffConditioningAndPredictionUseTheirSharedGroup)
{
    initializeMpi();
    const auto world = gpr::linalg::MpiContext::world();
    const int color = world.rank % 2;
    MPI_Comm split = MPI_COMM_NULL;
    ASSERT_EQ(MPI_Comm_split(world.comm, color, -world.rank, &split),
              MPI_SUCCESS);
    auto communication = std::make_shared<gpr::linalg::MpiCommunicator>(split);
    ASSERT_EQ(MPI_Comm_free(&split), MPI_SUCCESS);
    gpr::RFFModel distributed(communication);
    gpr::RFFModel reference(
        std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_SELF));
    communication.reset();

    gpr::AtomsConfiguration conf;
    conf.atoms_mov.positions.resize(1, 6);
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type.setConstant(0);
    conf.pairtype.resize(1, 1);
    conf.pairtype(0, 0) = 0;
    conf.n_pt = 1;
    gpr::SexpatCF kernel;
    kernel.setMagnSigma2(1.0);
    kernel.getLengthScaleRef().resize(1, 1);
    kernel.setLengthScale(1.0);
    kernel.setConfInfo(conf);

    gpr::Observation training;
    training.R.resize(3, 6);
    training.R << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.2, 0.0, 0.0,
        0.0, 0.0, 0.0, 1.4, 0.0, 0.0;
    training.E.resize(3, 1);
    training.E << -1.0 - color, -0.9 - color, -0.7 - color;
    training.G.resize(3, 6);
    training.G.setZero();
    for (int iteration = 0; iteration < 2 + color; ++iteration) {
        const int features = 16 + color + iteration;
        distributed.build(kernel, conf, training, features, 0.01, 0.01);
        reference.build(kernel, conf, training, features, 0.01, 0.01);
        gpr::Observation prediction, expected;
        prediction.R = training.R;
        expected.R = training.R;
        distributed.calculatePotential(prediction);
        reference.calculatePotential(expected);
        EXPECT_LT((prediction.E - expected.E).norm(), 1e-10);
        EXPECT_LT((prediction.G - expected.G).norm(), 1e-10);
        distributed.calculateVariance(prediction);
        reference.calculateVariance(expected);
        EXPECT_LT((prediction.E - expected.E).norm(), 1e-10);
        EXPECT_LT((prediction.G - expected.G).norm(), 1e-10);
    }
}
TEST(MpiCommunicatorTest, GpPosteriorsRemainIndependentAcrossSplitGroups)
{
    initializeMpi();
    const auto world = gpr::linalg::MpiContext::world();
    const int color = world.rank % 2;
    MPI_Comm split = MPI_COMM_NULL;
    ASSERT_EQ(MPI_Comm_split(world.comm, color, -world.rank, &split),
              MPI_SUCCESS);
    auto communication = std::make_shared<gpr::linalg::MpiCommunicator>(split);
    ASSERT_EQ(MPI_Comm_free(&split), MPI_SUCCESS);
    auto serial = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_SELF);

    gpr::AtomsConfiguration conf;
    conf.positions.resize(1, 6);
    conf.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    conf.is_frozen.resize(1, 2);
    conf.is_frozen.setZero();
    conf.id.resize(1, 2);
    conf.id << 0, 1;
    conf.atomicNrs.resize(1, 2);
    conf.atomicNrs.setConstant(1);
    conf.type.resize(1, 2);
    conf.type.setZero();
    conf.atoms_mov.resize(2);
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type.setZero();
    conf.atoms_mov.positions = conf.positions;
    conf.pairtype.resize(1, 1);
    conf.pairtype(0, 0) = 0;
    conf.n_pt = 1;
    gpr::Observation training;
    const int count = 3 + color;
    training.R.resize(count, 6);
    training.E.resize(count, 1);
    training.G.resize(count, 6);
    training.G.setZero();
    for (int row = 0; row < count; ++row) {
        const double radius = 0.9 + 0.1 * row;
        const double displacement = radius - 1.0;
        training.R.row(row) << 0.0, 0.0, 0.0, radius, 0.0, 0.0;
        training.E(row, 0) = 0.5 * displacement * displacement + color;
        training.G(row, 0) = -displacement;
        training.G(row, 3) = displacement;
    }
    const auto configure = [&](gpr::GaussianProcessRegression& model,
                               bool hssvd) {
        gpr::InputParameters parameters;
        parameters.gp_sigma2.value = 1e-3;
        parameters.sigma2.value = 1e-3;
        parameters.jitter_sigma2.value = 1e-10;
        parameters.report_level.value = 0;
        model.initialize(parameters, conf);
        model.setHssvdBackend(hssvd);
        model.setHssvdDualLapackRrr(hssvd);
        model.setHyperparameters(training, conf, false, false, false);
        model.getLikGaussian().setSigma2(1e-3);
        model.getConstantCovarianceFunction().setConstSigma2(1.0);
        auto& kernel = model.getSexpAtCovarianceFunction();
        kernel.getLengthScaleRef().resize(1, 1);
        kernel.setLengthScale(1.0);
        kernel.setMagnSigma2(1.0);
        kernel.setConfInfo(conf);
        model.updateModelWithFullData(training);
    };
    for (const bool hssvd: {false, true}) {
        gpr::GaussianProcessRegression distributed(communication),
            sibling(communication), reference(serial);
        configure(distributed, hssvd);
        configure(reference, hssvd);
        configure(sibling, !hssvd);
        for (int iteration = 0; iteration < 2 + color; ++iteration) {
            gpr::Observation prediction, expected;
            prediction.R = training.R;
            expected.R = training.R;
            prediction.R(0, 3) += 0.03;
            expected.R(0, 3) += 0.03;
            distributed.calculatePotentialDispatched(prediction);
            reference.calculatePotentialDispatched(expected);
            EXPECT_LT((prediction.E - expected.E).norm(), 1e-8);
            EXPECT_LT((prediction.G - expected.G).norm(), 1e-8);
            distributed.calculateVarianceDispatched(prediction);
            reference.calculateVarianceDispatched(expected);
            EXPECT_LT((prediction.E - expected.E).norm(), 1e-8);
            EXPECT_LT((prediction.G - expected.G).norm(), 1e-8);
        }
    }
}
#endif
