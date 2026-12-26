// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "CapnpParamsTest.h"

#include <capnp/any.h>
#include <capnp/message.h>
#include <capnp/serialize.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../../structures/Structures.h"
#include "gpr/auxiliary/ProblemSetUp.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "managers/io/CapnProtoManager.h"
#include "managers/io/FileManager.h"
#include "managers/io/UnifiedConfigMessage.h"
#include "schema/gprd_params.capnp.h"
#include "schema/params.capnp.h"

namespace gpr {
namespace tests {

namespace {

template <typename Bounded>
std::size_t pointerSlots(Bounded bounded)
{
    return static_cast<std::size_t>(capnp::unbound(bounded));
}

std::vector<capnp::word> readFixtureWords(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Could not open fixture: " + path);
    }
    in.seekg(0, std::ios::end);
    const auto size = static_cast<std::size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    if (size == 0 || size % sizeof(capnp::word) != 0) {
        throw std::runtime_error(
            "Fixture must contain complete Cap'n Proto words: " + path);
    }

    std::vector<capnp::word> words(size / sizeof(capnp::word));
    in.read(reinterpret_cast<char*>(words.data()),
            static_cast<std::streamsize>(size));
    if (in.gcount() != static_cast<std::streamsize>(size)) {
        throw std::runtime_error("Could not read fixture: " + path);
    }
    return words;
}

}  // namespace
CapnpParamsTest::CapnpParamsTest() { }

CapnpParamsTest::~CapnpParamsTest() { }

TEST(ParameterLoading, LegacyVsCapnp)
{
    // --- Phase 1: Load parameters using the legacy FileManager ---
    gpr::InputParameters params_legacy;
    gpr::io::FileManager fm;
    ASSERT_NO_THROW({ fm.readInputFile("input/input.dat", params_legacy); })
        << "Test prerequisite failed: could not parse legacy input.dat";

    // --- Phase 2: Load parameters using the new Cap'n Proto loader ---
    gpr::InputParameters params_capnp;
    ASSERT_NO_THROW({
        gpr::io::loadParametersFromCapnp("input/capnp_params.bin",
                                         params_capnp);
    }) << "The new Cap'n Proto loader threw an exception.";

    // --- Phase 3: Assert that the two structures are identical ---

    // Integers & Bools
    EXPECT_EQ(params_legacy.i_dist.value, params_capnp.i_dist.value);
    EXPECT_EQ(params_legacy.i_run.value, params_capnp.i_run.value);
    EXPECT_EQ(params_legacy.actdist_fro.value, params_capnp.actdist_fro.value);
    EXPECT_EQ(params_legacy.num_iter_initrot.value,
              params_capnp.num_iter_initrot.value);
    EXPECT_EQ(params_legacy.num_iter_rot_gp.value,
              params_capnp.num_iter_rot_gp.value);
    EXPECT_EQ(params_legacy.num_bigiter.value, params_capnp.num_bigiter.value);
    EXPECT_EQ(params_legacy.num_iter.value, params_capnp.num_iter.value);
    EXPECT_EQ(params_legacy.num_bigiter_initloc.value,
              params_capnp.num_bigiter_initloc.value);
    EXPECT_EQ(params_legacy.num_bigiter_initparam.value,
              params_capnp.num_bigiter_initparam.value);
    EXPECT_EQ(params_legacy.islarge_num_iter.value,
              params_capnp.islarge_num_iter.value);
    EXPECT_EQ(params_legacy.max_iter.value, params_capnp.max_iter.value);
    EXPECT_EQ(params_legacy.start_prune_at.value,
              params_capnp.start_prune_at.value);
    EXPECT_EQ(params_legacy.nprune_vals.value, params_capnp.nprune_vals.value);
    EXPECT_EQ(params_legacy.divisor_T_dimer_gp.value,
              params_capnp.divisor_T_dimer_gp.value);
    EXPECT_EQ(params_legacy.report_level.value,
              params_capnp.report_level.value);
    EXPECT_EQ(params_legacy.debug_level.value, params_capnp.debug_level.value);
    EXPECT_EQ(static_cast<bool>(params_legacy.initrot_nogp.value),
              static_cast<bool>(params_capnp.initrot_nogp.value));
    EXPECT_EQ(params_legacy.use_prune.value, params_capnp.use_prune.value);
    EXPECT_EQ(params_legacy.es_use_adaptive_threshold.value,
              params_capnp.es_use_adaptive_threshold.value);
    EXPECT_EQ(params_legacy.es_half_life.value,
              params_capnp.es_half_life.value);
    EXPECT_EQ(params_legacy.use_alpha_k_predict_mean.value,
              params_capnp.use_alpha_k_predict_mean.value);
    EXPECT_EQ(params_legacy.use_alpha_k_laplace_mean.value,
              params_capnp.use_alpha_k_laplace_mean.value);
    EXPECT_EQ(params_legacy.use_training_geometry_handle.value,
              params_capnp.use_training_geometry_handle.value);
    EXPECT_EQ(params_legacy.profile_predict_mean.value,
              params_capnp.profile_predict_mean.value);
    EXPECT_EQ(params_legacy.profile_energy_split.value,
              params_capnp.profile_energy_split.value);
    EXPECT_EQ(params_legacy.profile_gradient_split.value,
              params_capnp.profile_gradient_split.value);
    EXPECT_EQ(params_legacy.profile_dimer_times.value,
              params_capnp.profile_dimer_times.value);
    EXPECT_EQ(params_legacy.log_training_geometry.value,
              params_capnp.log_training_geometry.value);
    EXPECT_EQ(params_legacy.log_rank_block_cholesky.value,
              params_capnp.log_rank_block_cholesky.value);
    EXPECT_EQ(params_legacy.scalapack_block_size.value,
              params_capnp.scalapack_block_size.value);
    EXPECT_EQ(params_legacy.scalapack_nprow.value,
              params_capnp.scalapack_nprow.value);

    // Doubles
    EXPECT_DOUBLE_EQ(params_legacy.dimer_sep.value,
                     params_capnp.dimer_sep.value);
    EXPECT_DOUBLE_EQ(params_legacy.T_dimer.value, params_capnp.T_dimer.value);
    EXPECT_DOUBLE_EQ(params_legacy.T_anglerot_init.value,
                     params_capnp.T_anglerot_init.value);
    EXPECT_DOUBLE_EQ(params_legacy.T_anglerot_gp.value,
                     params_capnp.T_anglerot_gp.value);
    EXPECT_DOUBLE_EQ(params_legacy.disp_max.value, params_capnp.disp_max.value);
    EXPECT_DOUBLE_EQ(params_legacy.ratio_at_limit.value,
                     params_capnp.ratio_at_limit.value);
    EXPECT_DOUBLE_EQ(params_legacy.gp_sigma2.value,
                     params_capnp.gp_sigma2.value);
    EXPECT_DOUBLE_EQ(params_legacy.jitter_sigma2.value,
                     params_capnp.jitter_sigma2.value);
    EXPECT_DOUBLE_EQ(params_legacy.sigma2.value, params_capnp.sigma2.value);
    EXPECT_DOUBLE_EQ(params_legacy.prior_mu.value, params_capnp.prior_mu.value);
    EXPECT_DOUBLE_EQ(params_legacy.prior_nu.value, params_capnp.prior_nu.value);
    EXPECT_DOUBLE_EQ(params_legacy.prior_s2.value, params_capnp.prior_s2.value);
    EXPECT_DOUBLE_EQ(params_legacy.laplace_skip_scg_threshold.value,
                     params_capnp.laplace_skip_scg_threshold.value);
    EXPECT_DOUBLE_EQ(params_legacy.lambda.value, params_capnp.lambda.value);
    EXPECT_DOUBLE_EQ(params_legacy.lambda_limit.value,
                     params_capnp.lambda_limit.value);
    EXPECT_DOUBLE_EQ(params_legacy.tolerance_func.value,
                     params_capnp.tolerance_func.value);
    EXPECT_DOUBLE_EQ(params_legacy.tolerance_sol.value,
                     params_capnp.tolerance_sol.value);
    EXPECT_DOUBLE_EQ(params_legacy.prune_threshold.value,
                     params_capnp.prune_threshold.value);
    EXPECT_DOUBLE_EQ(params_legacy.rotation_removal_projection_threshold.value,
                     params_capnp.rotation_removal_projection_threshold.value);
    EXPECT_DOUBLE_EQ(params_legacy.es_threshold.value,
                     params_capnp.es_threshold.value);
    EXPECT_DOUBLE_EQ(params_legacy.es_adaptive_A.value,
                     params_capnp.es_adaptive_A.value);
    EXPECT_DOUBLE_EQ(params_legacy.es_adaptive_floor.value,
                     params_capnp.es_adaptive_floor.value);
    EXPECT_DOUBLE_EQ(params_legacy.es_t_min.value, params_capnp.es_t_min.value);
    EXPECT_DOUBLE_EQ(params_legacy.es_delta_explore.value,
                     params_capnp.es_delta_explore.value);

    // Strings
    EXPECT_STREQ(params_legacy.method_rot.value.c_str(),
                 params_capnp.method_rot.value.c_str());
    EXPECT_STREQ(params_legacy.method_trans.value.c_str(),
                 params_capnp.method_trans.value.c_str());
    EXPECT_STREQ(params_legacy.optimization_alg.value.c_str(),
                 params_capnp.optimization_alg.value.c_str());
    EXPECT_STREQ(params_legacy.check_derivative.value.c_str(),
                 params_capnp.check_derivative.value.c_str());
    EXPECT_STREQ(params_legacy.curvature_mode.value.c_str(),
                 params_capnp.curvature_mode.value.c_str());
    EXPECT_STREQ(params_legacy.debug_output_dir.value.c_str(),
                 params_capnp.debug_output_dir.value.c_str());
    EXPECT_STREQ(params_legacy.cutlass_plugin_path.value.c_str(),
                 params_capnp.cutlass_plugin_path.value.c_str());

    // Arrays
    for (int i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(params_legacy.dist_sp.value[i],
                         params_capnp.dist_sp.value[i]);
    }
    for (int i = 0; i < 2; ++i) {
        EXPECT_DOUBLE_EQ(params_legacy.param_trans.value[i],
                         params_capnp.param_trans.value[i]);
    }
    for (int i = 0; i < 9; ++i) {
        EXPECT_DOUBLE_EQ(params_legacy.cell_dimensions.value[i],
                         params_capnp.cell_dimensions.value[i]);
    }

    gpr::io::UnifiedConfigMessage shipped("input/capnp_params.bin");
    gpr::InputParameters through_unified;
    gpr::io::applyDimerConfigFromCapnp(shipped.reader(), through_unified);
    EXPECT_DOUBLE_EQ(through_unified.actdist_fro.value,
                     params_capnp.actdist_fro.value);
    EXPECT_DOUBLE_EQ(through_unified.T_dimer.value, params_capnp.T_dimer.value);
    EXPECT_EQ(through_unified.i_dist.value, params_capnp.i_dist.value);
}

TEST(ParameterLoading, LegacySchemaRoundTripsThroughTheUnifiedReader)
{
    capnp::MallocMessageBuilder message;
    auto legacy = message.initRoot<::InputParameters>();
    legacy.getProblem().setActdistFro(4.25);
    legacy.getProblem().setFinalConvergenceForce(0.017);
    legacy.getRunSelector().setIDist(2);
    legacy.getGpr().setGpSigma2(2.5e-4);
    const auto bytes = capnp::messageToFlatArray(message);
    capnp::FlatArrayMessageReader legacy_reader(bytes);
    EXPECT_TRUE(gpr::io::readerIsLegacyDimer(legacy_reader));
    const auto path =
        std::filesystem::temp_directory_path() / "legacy-gprd.capnp.bin";
    {
        std::ofstream out(path, std::ios::binary);
        const auto raw = bytes.asBytes();
        out.write(reinterpret_cast<const char*>(raw.begin()),
                  static_cast<std::streamsize>(raw.size()));
    }

    gpr::InputParameters direct;
    gpr::io::loadParametersFromCapnp(path.string(), direct);
    gpr::io::UnifiedConfigMessage unified(path.string());
    gpr::InputParameters via;
    gpr::io::applyDimerConfigFromCapnp(unified.reader(), via);
    EXPECT_DOUBLE_EQ(via.actdist_fro.value, direct.actdist_fro.value);
    EXPECT_DOUBLE_EQ(via.actdist_fro.value, 4.25);
    EXPECT_DOUBLE_EQ(via.T_dimer.value, 0.017);
    EXPECT_EQ(via.i_dist.value, 2);
    EXPECT_DOUBLE_EQ(via.gp_sigma2.value, 2.5e-4);
    std::filesystem::remove(path);
}

TEST(ParameterLoading, LegacyBinaryKeepsCallerOptionsAndRejectsUnknownNorms)
{
    using Norm = ::ConvergenceForceNorm;
    const auto path =
        std::filesystem::temp_directory_path() / "legacy-binary-dimer.toml";
    auto write = [&](Norm norm) {
        capnp::MallocMessageBuilder message;
        auto legacy = message.initRoot<::InputParameters>();
        legacy.getProblem().setConvergenceForceNorm(norm);
        legacy.getProblem().setActdistFro(7.0);
        const auto bytes = capnp::messageToFlatArray(message);
        const auto raw = bytes.asBytes();
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(raw.begin()),
                  static_cast<std::streamsize>(raw.size()));
        ASSERT_TRUE(out.good());
    };
    gpr::InputParameters direct;
    direct.use_rigid_null_deflation.value = true;
    const Norm norms[] = {Norm::L2_NORM, Norm::LINF_NORM,
                          Norm::MAX_FORCE_ON_ATOM};
    int expected = 0;
    for (auto norm: norms) {
        write(norm);
        gpr::io::loadParametersFromCapnp(path.string(), direct);
        EXPECT_EQ(direct.convergence_force_norm.value, expected++);
        EXPECT_TRUE(direct.use_rigid_null_deflation.value);
        EXPECT_DOUBLE_EQ(direct.actdist_fro.value, 7.0);
    }
    direct.actdist_fro.value = 9.0;
    write(static_cast<Norm>(65535));
    EXPECT_THROW(gpr::io::loadParametersFromCapnp(path.string(), direct),
                 std::runtime_error);
    EXPECT_DOUBLE_EQ(direct.actdist_fro.value, 9.0);
    std::filesystem::remove(path);
}

TEST(ParameterLoading, LegacyReaderRejectsUnifiedRootsAndNonRegularFiles)
{
    const auto path =
        std::filesystem::temp_directory_path() / "legacy-wrong-root.bin";
    {
        capnp::MallocMessageBuilder message;
        auto root = message.initRoot<gpr::schema::InputParameters>();
        root.getMethod().initDimer().setActdistFro(8.0);
        const auto bytes = capnp::messageToFlatArray(message);
        const auto raw = bytes.asBytes();
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(raw.begin()),
                  static_cast<std::streamsize>(raw.size()));
        ASSERT_TRUE(out.good());
    }
    gpr::InputParameters direct;
    direct.actdist_fro.value = 6.0;
    EXPECT_THROW(gpr::io::loadParametersFromCapnp(path.string(), direct),
                 std::runtime_error);
    EXPECT_DOUBLE_EQ(direct.actdist_fro.value, 6.0);
    std::filesystem::remove(path);
    const auto directory = path.parent_path().string();
    EXPECT_THROW(gpr::io::loadParametersFromCapnp(directory, direct),
                 std::runtime_error);
    EXPECT_THROW((void)gpr::io::UnifiedConfigMessage(directory),
                 std::runtime_error);
}

TEST(ParameterLoading, CurrentSchemaIsNotReadAsLegacy)
{
    capnp::MallocMessageBuilder message;
    auto written = message.initRoot<gpr::schema::InputParameters>();
    written.setSchemaVersion(gpr::schema::CURRENT_SCHEMA_VERSION);
    written.getMethod().initDimer().setActdistFro(9.5);
    written.getGpr().setGpSigma2(7.5e-4);
    const auto bytes = capnp::messageToFlatArray(message);
    capnp::FlatArrayMessageReader reader(bytes);
    EXPECT_FALSE(gpr::io::readerIsLegacyDimer(reader));
    const auto path =
        std::filesystem::temp_directory_path() / "unified-params.capnp.bin";
    {
        std::ofstream out(path, std::ios::binary);
        const auto raw = bytes.asBytes();
        out.write(reinterpret_cast<const char*>(raw.begin()),
                  static_cast<std::streamsize>(raw.size()));
    }
    gpr::io::UnifiedConfigMessage unified(path.string());
    gpr::InputParameters via;
    gpr::io::applyDimerConfigFromCapnp(unified.reader(), via);
    EXPECT_DOUBLE_EQ(via.actdist_fro.value, 9.5);
    EXPECT_DOUBLE_EQ(via.gp_sigma2.value, 7.5e-4);
    std::filesystem::remove(path);
}

TEST(ParameterLoading, HistoricalUnifiedBinaryKeepsItsUnifiedLayout)
{
    // Generated from schema/params.capnp at
    // 78b19b38305d4469994702ef7e5ba276a79128e1, before later top-level
    // schema additions. This is a serialized historical unified message, not a
    // hand-crafted root shape.
    const auto fixture_path = "tests/data/older-unified-params.bin";
    const auto fixture_words = readFixtureWords(fixture_path);
    capnp::FlatArrayMessageReader reader(kj::ArrayPtr<const capnp::word>(
        fixture_words.data(), fixture_words.size()));
    const auto any =
        reader.getRoot<capnp::AnyPointer>().getAs<capnp::AnyStruct>();
    const std::size_t fixture_root_pointers = any.getPointerSection().size();
    const std::size_t legacy_root_pointers =
        pointerSlots(capnp::_::structSize<::InputParameters>().pointers);
    const std::size_t current_root_pointers = pointerSlots(
        capnp::_::structSize<gpr::schema::InputParameters>().pointers);
    EXPECT_EQ(legacy_root_pointers, 15u);
    EXPECT_EQ(fixture_root_pointers, 22u);
    // The unified-reader discriminator depends on this exact current root
    // layout; a schema addition must deliberately update this compatibility
    // pin. 24 counted InputParameters.oraclePlugin (schema version 4).
    // 25 counts InputParameters.gpInit (schema version 7).
    EXPECT_EQ(current_root_pointers, 25u);
    EXPECT_FALSE(gpr::io::readerIsLegacyDimer(reader));

    gpr::io::UnifiedConfigMessage unified(fixture_path);
    EXPECT_EQ(unified.reader().getRunSelector().getIDist(), 17);
    EXPECT_EQ(unified.reader().getSchemaVersion(), 1);
}

// Versions 3 and 4 stay as released. Develop publishes version 5 for the
// vibrational stencil and version 6 for stablePosteriorVariance. gpInit is
// version 7.
TEST(ParameterLoading, SchemaVersionBumpsByOneFromOraclePlugin)
{
    EXPECT_EQ(gpr::schema::CURRENT_SCHEMA_VERSION, 7);

    const auto read = [](const char* path) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error(std::string("missing ") + path);
        return std::string(std::istreambuf_iterator<char>(in),
                           std::istreambuf_iterator<char>());
    };
    const std::string schema = read("schema/params.capnp");
    const std::string reference =
        read("docs/orgmode/reference/bindings/capnp.org");
    EXPECT_NE(schema.find("3, InputParameters.potentialConfig"),
              std::string::npos);
    EXPECT_NE(schema.find("4, InputParameters.oraclePlugin"),
              std::string::npos);
    EXPECT_NE(schema.find("5, NebParams.vibrationalStencil"),
              std::string::npos);
    EXPECT_NE(schema.find("6, Uncertainty.stablePosteriorVariance"),
              std::string::npos);
    EXPECT_NE(schema.find("7, InputParameters.gpInit"), std::string::npos);
    EXPECT_EQ(schema.find("5, Uncertainty.stablePosteriorVariance"),
              std::string::npos);
    EXPECT_EQ(schema.find("7, Uncertainty.stablePosteriorVariance"),
              std::string::npos);
    EXPECT_EQ(schema.find("const currentSchemaVersion :UInt16 = 5;"),
              std::string::npos);
    EXPECT_EQ(schema.find("const currentSchemaVersion :UInt16 = 6;"),
              std::string::npos);
    EXPECT_NE(schema.find("const currentSchemaVersion :UInt16 = 7;"),
              std::string::npos);
    EXPECT_EQ(schema.find("const currentSchemaVersion :UInt16 = 8;"),
              std::string::npos);
    EXPECT_NE(reference.find("|       3 | =InputParameters.potentialConfig="),
              std::string::npos);
    EXPECT_NE(reference.find("|       4 | =InputParameters.oraclePlugin="),
              std::string::npos);
    EXPECT_NE(reference.find("|       5 | =NebParams.vibrationalStencil="),
              std::string::npos);
    EXPECT_NE(
        reference.find("|       6 | =Uncertainty.stablePosteriorVariance="),
        std::string::npos);
    EXPECT_NE(reference.find("|       7 | =InputParameters.gpInit="),
              std::string::npos);
    EXPECT_EQ(reference.find("|       8 |"), std::string::npos);
    EXPECT_EQ(
        reference.find("|       5 | =Uncertainty.stablePosteriorVariance="),
        std::string::npos);
}
namespace {

gpr::AtomsConfiguration twoAtomsForCapnpInit()
{
    gpr::AtomsConfiguration cfg;
    constexpr int n = 2;
    cfg.positions.resize(1, 3 * n);
    cfg.positions << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0;
    cfg.is_frozen.resize(1, n);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, n);
    cfg.id << 0, 1;
    cfg.atomicNrs.resize(1, n);
    cfg.atomicNrs.setConstant(18);
    cfg.type.resize(1, n);
    cfg.type.setZero();
    cfg.atoms_mov.resize(n);
    cfg.atoms_mov.type.setZero();
    cfg.atoms_mov.positions = cfg.positions;
    cfg.pairtype.resize(1, 1);
    cfg.pairtype.setConstant(EMPTY);
    cfg.n_pt = 0;
    aux::ProblemSetUp setup;
    setup.setPairtypeForMovingAtoms(cfg.atoms_mov.type, cfg.n_pt, cfg.pairtype);
    return cfg;
}

}  // namespace

TEST(ParameterLoading, OldLayoutFileLoadsPublishedPriorAndInitializes)
{
    gpr::InputParameters direct;
    ASSERT_NO_THROW(
        gpr::io::loadParametersFromCapnp("input/capnp_params.bin", direct));
    EXPECT_DOUBLE_EQ(direct.prior_mu.value, 0.0);
    EXPECT_DOUBLE_EQ(direct.prior_nu.value, 20.0);
    EXPECT_DOUBLE_EQ(direct.prior_s2.value, 1.0);

    gpr::io::UnifiedConfigMessage shipped("input/capnp_params.bin");
    gpr::InputParameters via_unified;
    gpr::io::applyDimerConfigFromCapnp(shipped.reader(), via_unified);
    EXPECT_DOUBLE_EQ(via_unified.prior_mu.value, 0.0);
    EXPECT_DOUBLE_EQ(via_unified.prior_nu.value, 20.0);
    EXPECT_DOUBLE_EQ(via_unified.prior_s2.value, 1.0);

    const auto cfg = twoAtomsForCapnpInit();
    gpr::GaussianProcessRegression model_direct;
    EXPECT_NO_THROW(model_direct.initialize(direct, cfg));
    gpr::GaussianProcessRegression model_unified;
    EXPECT_NO_THROW(model_unified.initialize(via_unified, cfg));
}

TEST(ParameterLoading, OmittedPriorMeansZerosBeforeSchemaFourAndPublishedAfter)
{
    const auto cfg = twoAtomsForCapnpInit();

    // Legacy message with null GprModel.prior pointer: it predates the
    // published defaults, so it keeps meaning zeros, which initialization
    // rejects by name.
    {
        capnp::MallocMessageBuilder message;
        auto legacy = message.initRoot<::InputParameters>();
        legacy.getGpr().setGpSigma2(1e-4);
        const auto bytes = capnp::messageToFlatArray(message);
        const auto path = std::filesystem::temp_directory_path() /
                          "legacy-omitted-prior.capnp.bin";
        {
            std::ofstream out(path, std::ios::binary);
            const auto raw = bytes.asBytes();
            out.write(reinterpret_cast<const char*>(raw.begin()),
                      static_cast<std::streamsize>(raw.size()));
        }

        gpr::InputParameters direct;
        gpr::io::loadParametersFromCapnp(path.string(), direct);
        EXPECT_DOUBLE_EQ(direct.prior_mu.value, 0.0);
        EXPECT_DOUBLE_EQ(direct.prior_nu.value, 0.0);
        EXPECT_DOUBLE_EQ(direct.prior_s2.value, 0.0);
        gpr::GaussianProcessRegression model;
        EXPECT_THROW(model.initialize(direct, cfg), std::invalid_argument);

        gpr::io::UnifiedConfigMessage unified(path.string());
        gpr::InputParameters via;
        gpr::io::applyDimerConfigFromCapnp(unified.reader(), via);
        EXPECT_DOUBLE_EQ(via.prior_mu.value, 0.0);
        EXPECT_DOUBLE_EQ(via.prior_nu.value, 0.0);
        EXPECT_DOUBLE_EQ(via.prior_s2.value, 0.0);
        gpr::GaussianProcessRegression model_via;
        EXPECT_THROW(model_via.initialize(via, cfg), std::invalid_argument);

        std::filesystem::remove(path);
    }

    // Current-schema message with null GprModel.prior pointer.
    {
        capnp::MallocMessageBuilder message;
        auto written = message.initRoot<gpr::schema::InputParameters>();
        written.setSchemaVersion(gpr::schema::CURRENT_SCHEMA_VERSION);
        written.getGpr().setGpSigma2(1e-4);
        const auto bytes = capnp::messageToFlatArray(message);
        const auto path = std::filesystem::temp_directory_path() /
                          "unified-omitted-prior.capnp.bin";
        {
            std::ofstream out(path, std::ios::binary);
            const auto raw = bytes.asBytes();
            out.write(reinterpret_cast<const char*>(raw.begin()),
                      static_cast<std::streamsize>(raw.size()));
        }

        gpr::io::UnifiedConfigMessage unified(path.string());
        gpr::InputParameters via;
        gpr::io::applyDimerConfigFromCapnp(unified.reader(), via);
        EXPECT_DOUBLE_EQ(via.prior_mu.value, 0.0);
        EXPECT_DOUBLE_EQ(via.prior_nu.value, 20.0);
        EXPECT_DOUBLE_EQ(via.prior_s2.value, 1.0);
        gpr::GaussianProcessRegression model;
        EXPECT_NO_THROW(model.initialize(via, cfg));

        std::filesystem::remove(path);
    }
}

TEST(ParameterLoading, ExplicitCustomPriorRoundTripsAndZeroIsStillRejected)
{
    const auto cfg = twoAtomsForCapnpInit();

    // Non-default custom prior round-trips cleanly without XOR corruption.
    {
        capnp::MallocMessageBuilder message;
        auto legacy = message.initRoot<::InputParameters>();
        auto prior = legacy.getGpr().getPrior();
        prior.setMu(0.25);
        prior.setNu(28.0);
        prior.setS2(1.5);
        const auto bytes = capnp::messageToFlatArray(message);
        const auto path = std::filesystem::temp_directory_path() /
                          "legacy-custom-prior.capnp.bin";
        {
            std::ofstream out(path, std::ios::binary);
            const auto raw = bytes.asBytes();
            out.write(reinterpret_cast<const char*>(raw.begin()),
                      static_cast<std::streamsize>(raw.size()));
        }

        gpr::InputParameters loaded;
        gpr::io::loadParametersFromCapnp(path.string(), loaded);
        EXPECT_DOUBLE_EQ(loaded.prior_mu.value, 0.25);
        EXPECT_DOUBLE_EQ(loaded.prior_nu.value, 28.0);
        EXPECT_DOUBLE_EQ(loaded.prior_s2.value, 1.5);
        gpr::GaussianProcessRegression model;
        EXPECT_NO_THROW(model.initialize(loaded, cfg));

        std::filesystem::remove(path);
    }

    // Explicit zero nu stays zero and is rejected by initialize().
    {
        capnp::MallocMessageBuilder message;
        auto legacy = message.initRoot<::InputParameters>();
        auto prior = legacy.getGpr().getPrior();
        prior.setMu(0.0);
        prior.setNu(0.0);
        prior.setS2(1.0);
        const auto bytes = capnp::messageToFlatArray(message);
        const auto path = std::filesystem::temp_directory_path() /
                          "legacy-zero-prior.capnp.bin";
        {
            std::ofstream out(path, std::ios::binary);
            const auto raw = bytes.asBytes();
            out.write(reinterpret_cast<const char*>(raw.begin()),
                      static_cast<std::streamsize>(raw.size()));
        }

        gpr::InputParameters loaded;
        gpr::io::loadParametersFromCapnp(path.string(), loaded);
        EXPECT_DOUBLE_EQ(loaded.prior_nu.value, 0.0);
        gpr::GaussianProcessRegression extended_model;
        EXPECT_NO_THROW(extended_model.initialize(loaded, cfg));
        EXPECT_THROW(
            extended_model.setModelProfile(gpr::GPModelProfile::GPRD_ZBL),
            std::invalid_argument);

        gpr::GaussianProcessRegression classic_model;
        classic_model.setModelProfile(gpr::GPModelProfile::GPRD_ZBL);
        EXPECT_THROW(classic_model.initialize(loaded, cfg),
                     std::invalid_argument);

        std::filesystem::remove(path);
    }
}

TEST(ParameterLoading, SchemaVersionFiveRoundTripsAndRejectsNewerVersions)
{
    EXPECT_EQ(gpr::schema::CURRENT_SCHEMA_VERSION, 7u);
    {
        std::ifstream doc("docs/orgmode/development/design/params_capnp.org");
        ASSERT_TRUE(doc.is_open());
        const std::string text((std::istreambuf_iterator<char>(doc)),
                               std::istreambuf_iterator<char>());
        EXPECT_NE(text.find("=currentSchemaVersion=\nis 7."),
                  std::string::npos);
    }

    const auto cfg = twoAtomsForCapnpInit();

    // v1 fixture still loads cleanly.
    {
        gpr::io::UnifiedConfigMessage v1("tests/data/older-unified-params.bin");
        EXPECT_EQ(v1.reader().getSchemaVersion(), 1u);
        gpr::InputParameters loaded;
        EXPECT_NO_THROW(
            gpr::io::applyDimerConfigFromCapnp(v1.reader(), loaded));
    }

    // v3 message with omitted prior keeps its old meaning of zeros.
    {
        capnp::MallocMessageBuilder message;
        auto written = message.initRoot<gpr::schema::InputParameters>();
        written.setSchemaVersion(3);
        written.getGpr().setGpSigma2(1e-4);
        const auto bytes = capnp::messageToFlatArray(message);
        const auto path = std::filesystem::temp_directory_path() /
                          "v3-omitted-prior.capnp.bin";
        {
            std::ofstream out(path, std::ios::binary);
            const auto raw = bytes.asBytes();
            out.write(reinterpret_cast<const char*>(raw.begin()),
                      static_cast<std::streamsize>(raw.size()));
        }
        gpr::io::UnifiedConfigMessage unified(path.string());
        EXPECT_EQ(unified.reader().getSchemaVersion(), 3u);
        gpr::InputParameters via;
        gpr::io::applyDimerConfigFromCapnp(unified.reader(), via);
        EXPECT_DOUBLE_EQ(via.prior_mu.value, 0.0);
        EXPECT_DOUBLE_EQ(via.prior_nu.value, 0.0);
        EXPECT_DOUBLE_EQ(via.prior_s2.value, 0.0);
        gpr::GaussianProcessRegression model;
        EXPECT_THROW(model.initialize(via, cfg), std::invalid_argument);
        std::filesystem::remove(path);
    }

    // v3 message with custom prior round-trips cleanly.
    {
        capnp::MallocMessageBuilder message;
        auto written = message.initRoot<gpr::schema::InputParameters>();
        written.setSchemaVersion(3);
        auto prior = written.getGpr().getPrior();
        prior.setMu(0.15);
        prior.setNu(12.0);
        prior.setS2(2.5);
        const auto bytes = capnp::messageToFlatArray(message);
        const auto path = std::filesystem::temp_directory_path() /
                          "v3-custom-prior.capnp.bin";
        {
            std::ofstream out(path, std::ios::binary);
            const auto raw = bytes.asBytes();
            out.write(reinterpret_cast<const char*>(raw.begin()),
                      static_cast<std::streamsize>(raw.size()));
        }
        gpr::io::UnifiedConfigMessage unified(path.string());
        gpr::InputParameters via;
        gpr::io::applyDimerConfigFromCapnp(unified.reader(), via);
        EXPECT_DOUBLE_EQ(via.prior_mu.value, 0.15);
        EXPECT_DOUBLE_EQ(via.prior_nu.value, 12.0);
        EXPECT_DOUBLE_EQ(via.prior_s2.value, 2.5);
        std::filesystem::remove(path);
    }

    // A message newer than currentSchemaVersion is rejected cleanly.
    {
        capnp::MallocMessageBuilder message;
        auto written = message.initRoot<gpr::schema::InputParameters>();
        written.setSchemaVersion(gpr::schema::CURRENT_SCHEMA_VERSION + 1);
        const auto bytes = capnp::messageToFlatArray(message);
        const auto path =
            std::filesystem::temp_directory_path() / "newer-version.capnp.bin";
        {
            std::ofstream out(path, std::ios::binary);
            const auto raw = bytes.asBytes();
            out.write(reinterpret_cast<const char*>(raw.begin()),
                      static_cast<std::streamsize>(raw.size()));
        }
        EXPECT_THROW((void)gpr::io::UnifiedConfigMessage(path.string()),
                     std::runtime_error);
        std::filesystem::remove(path);
    }

    // Legacy -> unified conversion stamps CURRENT_SCHEMA_VERSION and writes
    // an omitted legacy prior as explicit zeros, not the published default.
    {
        capnp::MallocMessageBuilder message;
        auto legacy = message.initRoot<::InputParameters>();
        legacy.getGpr().setGpSigma2(1e-4);
        const auto bytes = capnp::messageToFlatArray(message);
        const auto path = std::filesystem::temp_directory_path() /
                          "legacy-to-v4-omitted.capnp.bin";
        {
            std::ofstream out(path, std::ios::binary);
            const auto raw = bytes.asBytes();
            out.write(reinterpret_cast<const char*>(raw.begin()),
                      static_cast<std::streamsize>(raw.size()));
        }
        gpr::io::UnifiedConfigMessage unified(path.string());
        EXPECT_EQ(unified.reader().getSchemaVersion(),
                  gpr::schema::CURRENT_SCHEMA_VERSION);
        EXPECT_TRUE(unified.reader().getGpr().hasPrior());
        EXPECT_DOUBLE_EQ(unified.reader().getGpr().getPrior().getNu(), 0.0);
        EXPECT_DOUBLE_EQ(unified.reader().getGpr().getPrior().getS2(), 0.0);
        std::filesystem::remove(path);
    }
}

TEST(ParameterLoading, DevelopSchemaVersionFourOmittedPriorStaysZero)
{
    // A version 4 message the way develop writes it: schemaVersion 4 and
    // the gpr.prior pointer left null. The schema default would decode that
    // pointer as (0, 20, 1); the loader must keep the old meaning of zeros.
    const auto cfg = twoAtomsForCapnpInit();
    capnp::MallocMessageBuilder message;
    auto written = message.initRoot<gpr::schema::InputParameters>();
    written.setSchemaVersion(4);
    written.getGpr().setGpSigma2(1e-4);
    EXPECT_FALSE(written.getGpr().hasPrior());
    const auto bytes = capnp::messageToFlatArray(message);
    const auto path = std::filesystem::temp_directory_path() /
                      "develop-v4-omitted-prior.capnp.bin";
    {
        std::ofstream out(path, std::ios::binary);
        const auto raw = bytes.asBytes();
        out.write(reinterpret_cast<const char*>(raw.begin()),
                  static_cast<std::streamsize>(raw.size()));
    }

    gpr::io::UnifiedConfigMessage unified(path.string());
    EXPECT_EQ(unified.reader().getSchemaVersion(), 4u);
    EXPECT_FALSE(unified.reader().getGpr().hasPrior());
    EXPECT_DOUBLE_EQ(unified.reader().getGpr().getPrior().getNu(), 20.0);
    EXPECT_DOUBLE_EQ(unified.reader().getGpr().getPrior().getS2(), 1.0);
    gpr::InputParameters via;
    gpr::io::applyDimerConfigFromCapnp(unified.reader(), via);
    EXPECT_DOUBLE_EQ(via.prior_mu.value, 0.0);
    EXPECT_DOUBLE_EQ(via.prior_nu.value, 0.0);
    EXPECT_DOUBLE_EQ(via.prior_s2.value, 0.0);
    gpr::GaussianProcessRegression model;
    EXPECT_THROW(model.initialize(via, cfg), std::invalid_argument);
    std::filesystem::remove(path);
}

TEST(ParameterLoading, SchemaVersionFiveOmittedPriorUsesPublishedDefault)
{
    const auto cfg = twoAtomsForCapnpInit();
    capnp::MallocMessageBuilder message;
    auto written = message.initRoot<gpr::schema::InputParameters>();
    written.setSchemaVersion(5);
    written.getGpr().setGpSigma2(1e-4);
    EXPECT_FALSE(written.getGpr().hasPrior());
    const auto bytes = capnp::messageToFlatArray(message);
    const auto path =
        std::filesystem::temp_directory_path() / "v5-omitted-prior.capnp.bin";
    {
        std::ofstream out(path, std::ios::binary);
        const auto raw = bytes.asBytes();
        out.write(reinterpret_cast<const char*>(raw.begin()),
                  static_cast<std::streamsize>(raw.size()));
    }

    gpr::io::UnifiedConfigMessage unified(path.string());
    EXPECT_EQ(unified.reader().getSchemaVersion(), 5u);
    EXPECT_EQ(gpr::schema::CURRENT_SCHEMA_VERSION, 7u);
    gpr::InputParameters via;
    gpr::io::applyDimerConfigFromCapnp(unified.reader(), via);
    EXPECT_DOUBLE_EQ(via.prior_mu.value, 0.0);
    EXPECT_DOUBLE_EQ(via.prior_nu.value, 20.0);
    EXPECT_DOUBLE_EQ(via.prior_s2.value, 1.0);
    gpr::GaussianProcessRegression model;
    EXPECT_NO_THROW(model.initialize(via, cfg));
    std::filesystem::remove(path);
}

} /* namespace tests */
} /* namespace gpr */
