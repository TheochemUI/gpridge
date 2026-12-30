// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Round-trip coverage for the config-file-first CLI: TOML -> unified-schema
// capnp message (managers/io/TomlConfigLoader.h) -> GPNEBConfig /
// OCINEBConfig / MetatomicConfigFields / NebDriverConfig (managers/io/
// CapnProtoManager.h's apply*FromCapnp family). Complements
// CapnpNebLoaderTest.cpp, which covers the capnp-message -> GPNEBConfig leg
// in isolation; this file exercises the TOML -> capnp leg and the full
// pipeline together.

#include <capnp/any.h>
#include <capnp/message.h>
#include <capnp/serialize.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <utility>

#include "gpr/ParameterDefaults.h"
#include "gpr/neb/GPNEB.h"
#include "gpr/neb/OCINEBController.h"
#include "managers/io/CapnProtoManager.h"
#include "managers/io/TomlConfigLoader.h"
#include "managers/io/UnifiedConfigMessage.h"
#include "schema/gprd_params.capnp.h"
#include "schema/params.capnp.h"

namespace {

std::string writeTempToml(const std::string& content)
{
    char tmpl[] = "/tmp/gprn_toml_test_XXXXXX";
    int fd = mkstemp(tmpl);
    EXPECT_GE(fd, 0);
    close(fd);
    std::string path(tmpl);
    std::ofstream out(path);
    out << content;
    out.close();
    return path;
}

std::string writeMessage(capnp::MessageBuilder& message)
{
    const auto words = capnp::messageToFlatArray(message);
    const auto bytes = words.asBytes();
    const auto path = writeTempToml("");
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(bytes.begin()),
                 static_cast<std::streamsize>(bytes.size()));
    output.close();
    EXPECT_TRUE(output) << path;
    return path;
}

// The message a writer whose InputParameters root has `data_words` data
// words and `pointers` pointers emits for the fields of `content` it has:
// the shared part of each section is copied, the rest is zero or null.
std::string writeRootOfSize(capnp::MessageBuilder& content,
                            std::uint16_t data_words, std::uint16_t pointers)
{
    const auto source = content.getRoot<capnp::AnyPointer>()
                            .asReader()
                            .getAs<capnp::AnyStruct>();
    capnp::MallocMessageBuilder message;
    auto root = message.getRoot<capnp::AnyPointer>().initAsAnyStruct(data_words,
                                                                     pointers);
    const auto source_data = source.getDataSection();
    auto data = root.getDataSection();
    std::copy_n(source_data.begin(), std::min(source_data.size(), data.size()),
                data.begin());
    const auto source_pointers = source.getPointerSection();
    auto pointer_section = root.getPointerSection();
    const auto shared_pointers =
        std::min(source_pointers.size(), pointer_section.size());
    for (unsigned int i = 0; i < shared_pointers; ++i)
        pointer_section[i].set(source_pointers[i]);
    return writeMessage(message);
}

// What UnifiedConfigMessage throws for `path`; empty when it reads the file.
std::string loadError(const std::string& path)
{
    try {
        gpr::io::UnifiedConfigMessage reader(path);
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return {};
}

constexpr const char* kNoRevision = "matches no InputParameters revision";

TEST(TomlConfigLoader, ResolveBandNormAliasesBeforeEncoding)
{
    using Norm = gpr::schema::ConvergenceForceNorm;
    const struct {
        const char* name;
        Norm expected;
    } cases[] = {{"l2Euclidean", Norm::L2_NORM},
                 {"maxComponentLinf", Norm::LINF_NORM},
                 {"maxAtomL2", Norm::MAX_FORCE_ON_ATOM},
                 {"norm", Norm::L2_NORM},
                 {"max_component", Norm::LINF_NORM},
                 {"fmax", Norm::MAX_FORCE_ON_ATOM}};
    for (const auto& test: cases) {
        SCOPED_TRACE(test.name);
        const auto path =
            writeTempToml(std::string("[band]\nconvergence_force_norm = \"") +
                          test.name + "\"\n");
        capnp::MallocMessageBuilder message;
        ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(path, message));
        std::remove(path.c_str());
        auto words = capnp::messageToFlatArray(message);
        capnp::FlatArrayMessageReader reader(words.asPtr());
        const auto field = reader.getRoot<gpr::schema::InputParameters>()
                               .getMethod()
                               .getNeb()
                               .getForceNorm();
        ASSERT_TRUE(field.isSelected());
        EXPECT_EQ(field.getSelected(), test.expected);
    }
}

TEST(TomlConfigLoader, ResolveCommandLineNormThroughTheBandCatalog)
{
    using Norm = ConvergenceNormType;
    using gpr::io::parseForceNormOption;
    for (const auto* name: {"l2", "l2Norm", "l2Euclidean", "norm", "NORM"})
        EXPECT_EQ(parseForceNormOption(name), Norm::L2_NORM) << name;
    for (const auto* name: {"linf", "linf_norm", "maxComponentLinf",
                            "max_component", "MAX_COMPONENT"})
        EXPECT_EQ(parseForceNormOption(name), Norm::LINF_NORM) << name;
    for (const auto* name: {"max_force_on_atom", "maxForceOnAtom", "maxAtomL2",
                            "fmax", "MAX_ATOM"})
        EXPECT_EQ(parseForceNormOption(name), Norm::MAX_FORCE_ON_ATOM) << name;
    for (const auto* name: {"", "auto", "Auto", "AUTO"})
        EXPECT_EQ(parseForceNormOption(name), std::nullopt) << name;
    for (const auto* name: {"rmsAtom", "rmsComponent", "unknown", "--help"})
        EXPECT_THROW(parseForceNormOption(name), std::invalid_argument) << name;
    EXPECT_THROW(parseForceNormOption(std::string("l2\0linf", 7)),
                 std::invalid_argument);
}

TEST(TomlConfigLoader, AutomaticNormDoesNotImportAResolverDefault)
{
    for (const std::string name: {"", "auto", "AUTO"}) {
        SCOPED_TRACE(name);
        const auto path = writeTempToml("[band]\nconvergence_force_norm = \"" +
                                        name + "\"\n");
        capnp::MallocMessageBuilder message;
        ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(path, message));
        std::remove(path.c_str());
        const auto neb = message.getRoot<gpr::schema::InputParameters>()
                             .asReader()
                             .getMethod()
                             .getNeb();
        EXPECT_TRUE(neb.getForceNorm().isAutomatic());
    }
}

TEST(TomlConfigLoader, RejectResolvedNormWithoutAWireRepresentation)
{
    for (const std::string name: {"rmsAtom", "rmsComponent"}) {
        SCOPED_TRACE(name);
        const auto path = writeTempToml("[band]\nconvergence_force_norm = \"" +
                                        name + "\"\n");
        capnp::MallocMessageBuilder message;
        EXPECT_THROW(gpr::io::loadInputParametersFromToml(path, message),
                     std::invalid_argument);
        std::remove(path.c_str());
    }
}

TEST(TomlConfigLoader, ExplicitBandForceNormSurvivesBinaryRoundTrip)
{
    for (const std::string norm: {"auto", "l2", "linf", "max_force_on_atom"}) {
        const auto path = writeTempToml("[band]\nconvergence_force_norm = \"" +
                                        norm + "\"\n");
        capnp::MallocMessageBuilder message;
        ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(path, message));
        std::remove(path.c_str());
        auto words = capnp::messageToFlatArray(message);
        capnp::FlatArrayMessageReader reader(words.asPtr());
        gpr::neb::GPNEBConfig config;
        gpr::io::applyNebConfigFromCapnp(
            reader.getRoot<gpr::schema::InputParameters>(), config);
        EXPECT_EQ(config.convergence_force_norm, gpr::parseForceNorm(norm));
    }
    const auto path =
        writeTempToml("[band]\nconvergence_force_norm = \"unrecognised\"\n");
    capnp::MallocMessageBuilder message;
    EXPECT_THROW(gpr::io::loadInputParametersFromToml(path, message),
                 std::invalid_argument);
    std::remove(path.c_str());
}

TEST(TomlConfigLoader, ResolvesCatalogEnumsByNameBeforeWritingTheWire)
{
    for (const char* text:
         {"[band]\nmode = 'gpAie'\n"
          "[gp]\nhyperparameter_mode = 'mapLbfgs'\n"
          "[uncertainty]\nmode = 'laplaceSlice'\nvariance_arm = 'psisRandom'\n"
          "[acquisition]\nkind = 'expectedImprovement'\n"
          "[trust]\nmetric = 'max1DLog'\n",
          "[band]\nmode = 'gp_aie'\n"
          "[gp]\nhyperparameter_mode = 'bb'\n"
          "[uncertainty]\nmode = 'laplace-slice'\nvariance_arm = 'psis'\n"
          "[acquisition]\nkind = 'ei'\n"
          "[trust]\nmetric = 'max_1d_log'\n"}) {
        SCOPED_TRACE(text);
        const auto path = writeTempToml(text);
        capnp::MallocMessageBuilder message;
        ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(path, message));
        std::remove(path.c_str());
        const auto params =
            message.getRoot<gpr::schema::InputParameters>().asReader();
        const auto band = params.getMethod().getNeb();
        EXPECT_EQ(band.getMode(), gpr::schema::NebMode::GP_AIE);
        EXPECT_EQ(band.getAcquisition(),
                  gpr::schema::AcquisitionType::EXPECTED_IMPROVEMENT);
        EXPECT_EQ(band.getTrust().getMetric(),
                  gpr::schema::DistanceMetric::MAX1_D_LOG);
        EXPECT_TRUE(params.getOptimizer().getWorkflowModeExplicit());
        EXPECT_EQ(params.getOptimizer().getWorkflowMode(),
                  gpr::schema::HyperparameterWorkflowMode::MAP_LBFGS);
        EXPECT_EQ(params.getUncertainty().getMode(),
                  gpr::schema::UncertaintyMode::LAPLACE_SLICE);
        EXPECT_EQ(params.getUncertainty().getVarianceArm(),
                  gpr::schema::VarianceArm::PSIS_RANDOM);
    }
    // The catalog knows gpLocal, which has no NebMode on this wire.
    const auto path = writeTempToml("[band]\nmode = 'gpLocal'\n");
    capnp::MallocMessageBuilder message;
    EXPECT_THROW(gpr::io::loadInputParametersFromToml(path, message),
                 std::invalid_argument);
    std::remove(path.c_str());
}

TEST(TomlConfigLoader, DocumentedEnumAliasesGiveTheSameBinaryMessage)
{
    std::ifstream input("tests/data/config_enum_aliases.tsv");
    ASSERT_TRUE(input.good());
    std::string key, canonical, alias;
    std::size_t rows = 0;
    while (input >> key >> canonical >> alias) {
        SCOPED_TRACE(key + " = " + alias);
        const auto dot = key.rfind('.');
        ASSERT_NE(dot, std::string::npos);
        const auto prefix =
            "[" + key.substr(0, dot) + "]\n" + key.substr(dot + 1) + " = '";
        auto encode = [&](const std::string& token) {
            const auto path = writeTempToml(prefix + token + "'\n");
            capnp::MallocMessageBuilder message;
            try {
                gpr::io::loadInputParametersFromToml(path, message);
            } catch (...) {
                std::remove(path.c_str());
                throw;
            }
            std::remove(path.c_str());
            const auto words = capnp::messageToFlatArray(message);
            const auto bytes = words.asBytes();
            return std::string(reinterpret_cast<const char*>(bytes.begin()),
                               bytes.size());
        };
        EXPECT_EQ(encode(alias), encode(canonical));
        ++rows;
    }
    EXPECT_TRUE(input.eof());
    EXPECT_GT(rows, 0u);
}

TEST(TomlConfigLoader, RoundTripRepresentativeFields)
{
    const std::string toml = R"toml(
[band]
nimages = 18
mode = "gp_oie"
climbing_image = true
spring_constant = 9.72
spring_constant_min = 0.972
sidpp = true
sidpp_geodesic = true

[band.mmf]
use_mmf = true

[gp]
hyperparameter_mode = "scg"
hyperparameter_objective = "loo"
no_output_norm = true
ls_prior = true

[gp.hssvd]
use_solver = true

[uncertainty]
mode = "map"
inner_unc_relative = 0.5

[acquisition]
kind = "tpe"

[trust]
metric = "rmsd"
radius = 0.75

[oracle]
potential = "metatomic"

[oracle.metatomic]
model = "pet-mad-xs-v1.5.0.ckpt"
device = "cpu"
rotations = 8
so3_policy = "adaptive"
uncertainty_threshold = 1e9

[run]
reactant = "reactant.con"
product = "product.con"
output = "gpr_neb_out.h5"
converged_force = 0.0514221
seed = 7
use_prune = true
)toml";

    const std::string path = writeTempToml(toml);

    capnp::MallocMessageBuilder message;
    testing::internal::CaptureStderr();
    ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(path, message));
    const std::string warning = testing::internal::GetCapturedStderr();
    std::remove(path.c_str());

    auto params = message.getRoot<gpr::schema::InputParameters>().asReader();

    gpr::neb::GPNEBConfig neb_cfg;
    ASSERT_NO_THROW(gpr::io::applyNebConfigFromCapnp(params, neb_cfg));
    gpr::neb::OCINEBConfig oci_cfg;
    ASSERT_NO_THROW(gpr::io::applyOciConfigFromCapnp(params, oci_cfg));
    gpr::io::MetatomicConfigFields meta_cfg;
    gpr::io::applyMetatomicConfigFromCapnp(params, meta_cfg);
    gpr::io::NebDriverConfig driver_cfg;
    ASSERT_NO_THROW(gpr::io::applyDriverConfigFromCapnp(params, driver_cfg));

    EXPECT_EQ(driver_cfg.n_images, 18);
    EXPECT_EQ(neb_cfg.mode, gpr::neb::NEBMode::GP_OIE);
    EXPECT_TRUE(neb_cfg.climbing_image);
    EXPECT_DOUBLE_EQ(neb_cfg.spring_constant, 9.72);
    EXPECT_DOUBLE_EQ(neb_cfg.spring_constant_min, 0.972);
    EXPECT_TRUE(neb_cfg.use_sidpp);
    EXPECT_TRUE(neb_cfg.sidpp_geodesic);
    EXPECT_TRUE(oci_cfg.use_mmf);
    EXPECT_EQ(neb_cfg.hyperparameter_mode,
              gpr::HyperparameterOptimizationMode::SCG);
    EXPECT_EQ(neb_cfg.hyperparameter_objective,
              gpr::HyperparameterObjectiveMode::LOO);
    EXPECT_TRUE(neb_cfg.disable_output_normalization);
    EXPECT_TRUE(neb_cfg.use_ls_prior);
    EXPECT_EQ(neb_cfg.uncertainty_mode, gpr::UncertaintyMode::MAP);
    EXPECT_DOUBLE_EQ(neb_cfg.inner_unc_relative, 0.5);
    EXPECT_EQ(neb_cfg.acquisition, gpr::neb::AcquisitionType::TPE);
    EXPECT_EQ(neb_cfg.trust_metric, DistanceMetricType::RMSD);
    EXPECT_DOUBLE_EQ(neb_cfg.trust_radius, 0.75);
    EXPECT_EQ(driver_cfg.potential, "metatomic");
    EXPECT_EQ(meta_cfg.model_path, "pet-mad-xs-v1.5.0.ckpt");
    EXPECT_EQ(meta_cfg.n_symmetry_rotations, 8);
    EXPECT_EQ(meta_cfg.so3_policy, gpr::neb::MetatomicSO3Policy::Adaptive);
    EXPECT_DOUBLE_EQ(meta_cfg.uncertainty_threshold, 1e9);
    EXPECT_EQ(driver_cfg.reactant, "reactant.con");
    EXPECT_EQ(driver_cfg.product, "product.con");
    EXPECT_DOUBLE_EQ(neb_cfg.conv_tol, 0.0514221);
    EXPECT_EQ(driver_cfg.seed, 7u);
    EXPECT_FALSE(driver_cfg.use_prune);
    EXPECT_NE(warning.find("run.use_prune is deprecated"), std::string::npos);
}

TEST(TomlConfigLoader, EmptyMetatomicTablePreservesCliDefault)
{
    const auto path = writeTempToml("[oracle.metatomic]\n");
    capnp::MallocMessageBuilder message;
    ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(path, message));
    std::remove(path.c_str());
    gpr::io::MetatomicConfigFields fields;
    gpr::io::applyMetatomicConfigFromCapnp(
        message.getRoot<gpr::schema::InputParameters>().asReader(), fields);
    EXPECT_DOUBLE_EQ(fields.uncertainty_threshold, 1.0);
}

// Override case: max_iterations / converged_force are readable from either
// [band] or [run] (see TomlConfigLoader.cpp::populateRun); [run] is applied
// after [band] and only overrides a field actually present in its own
// table, so a [run] value must win over a [band] value for the same field.
TEST(TomlConfigLoader, RunSectionOverridesBandForDualHomeFields)
{
    const std::string toml = R"toml(
[band]
max_iterations = 50
converged_force = 0.2

[run]
max_iterations = 999
converged_force = 0.0514221
)toml";

    const std::string path = writeTempToml(toml);
    capnp::MallocMessageBuilder message;
    ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(path, message));
    std::remove(path.c_str());

    auto params = message.getRoot<gpr::schema::InputParameters>().asReader();
    gpr::neb::GPNEBConfig neb_cfg;
    ASSERT_NO_THROW(gpr::io::applyNebConfigFromCapnp(params, neb_cfg));

    EXPECT_EQ(neb_cfg.max_outer_iter, 999);
    EXPECT_DOUBLE_EQ(neb_cfg.conv_tol, 0.0514221);
}

TEST(TomlConfigLoader, MissingFileThrows)
{
    capnp::MallocMessageBuilder message;
    EXPECT_THROW(gpr::io::loadInputParametersFromToml(
                     "/tmp/gprn_toml_test_does_not_exist.toml", message),
                 std::runtime_error);
}

TEST(TomlConfigLoader, NonAsciiBareKeyIsAParseError)
{
    // The key is bÞҤd_. The literal is split so that the d does not extend
    // the \xa4 escape.
    const auto path = writeTempToml(
        "b\xc3\x9e\xd2\xa4"
        "d_\n");
    capnp::MallocMessageBuilder message;
    EXPECT_THROW(gpr::io::loadInputParametersFromToml(path, message),
                 std::runtime_error);
    std::remove(path.c_str());
}

TEST(TomlConfigLoader, MalformedValueIsAParseError)
{
    // Each input breaks an assertion of the toml++ 3.4.0 parser: two array
    // elements that start with a terminator, then two incomplete date-times.
    for (const char* text:
         {"a=[}", "a=[[[[[[}\"i.i$", "a = 1987-03-16 1#", "a = 1987-03-16T:"}) {
        SCOPED_TRACE(text);
        const auto path = writeTempToml(text);
        capnp::MallocMessageBuilder message;
        EXPECT_THROW(gpr::io::loadInputParametersFromToml(path, message),
                     std::runtime_error);
        std::remove(path.c_str());
    }
}

TEST(TomlConfigLoader, EmptyTablesKeepCurrentSchemaDefaults)
{
    const auto path =
        writeTempToml("[band]\n[band.mmf]\n[gp]\n[gp.hssvd]\n[acquisition]\n");
    capnp::MallocMessageBuilder message;
    ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(path, message));
    std::remove(path.c_str());
    const auto params =
        message.getRoot<gpr::schema::InputParameters>().asReader();
    gpr::neb::GPNEBConfig neb;
    gpr::io::applyNebConfigFromCapnp(params, neb);
    EXPECT_EQ(neb.acquisition, gpr::neb::AcquisitionType::TPE);
    EXPECT_DOUBLE_EQ(neb.spring_constant, 5.0);
    EXPECT_EQ(neb.max_inner_iter_gp, 0);
    EXPECT_TRUE(neb.principled_nugget);
    EXPECT_TRUE(neb.use_ls_prior);
    gpr::neb::OCINEBConfig oci;
    gpr::io::applyOciConfigFromCapnp(params, oci);
    EXPECT_EQ(oci.max_steps, 0);
    EXPECT_EQ(oci.dimer_max_phases, 0);
    EXPECT_EQ(oci.dimer_max_inner_iter, 0);
}

TEST(TomlConfigLoader, OmittedOptimizerChoicesPreserveProfileSelection)
{
    const auto path = writeTempToml("[gp]\nls_prior = true\n");
    capnp::MallocMessageBuilder message;
    gpr::io::loadInputParametersFromToml(path, message);
    std::remove(path.c_str());
    gpr::neb::GPNEBConfig config;
    config.hyperparameter_mode = gpr::HyperparameterOptimizationMode::SCG;
    config.hyperparameter_objective =
        gpr::HyperparameterObjectiveMode::LOCAL_LOO;
    gpr::io::applyNebConfigFromCapnp(
        message.getRoot<gpr::schema::InputParameters>().asReader(), config);
    EXPECT_EQ(config.hyperparameter_mode,
              gpr::HyperparameterOptimizationMode::SCG);
    EXPECT_EQ(config.hyperparameter_objective,
              gpr::HyperparameterObjectiveMode::LOCAL_LOO);
    EXPECT_FALSE(config.hyperparameter_objective_explicit);
}

TEST(TomlConfigLoader, ExplicitDefaultOptimizerChoicesSurviveSerialization)
{
    const auto path = writeTempToml(
        "[gp]\nhyperparameter_mode = 'inla'\nhyperparameter_objective = "
        "'nlml'\n");
    capnp::MallocMessageBuilder message;
    gpr::io::loadInputParametersFromToml(path, message);
    std::remove(path.c_str());
    const auto words = capnp::messageToFlatArray(message);
    capnp::FlatArrayMessageReader binary(words.asPtr());
    gpr::neb::GPNEBConfig config;
    config.hyperparameter_mode = gpr::HyperparameterOptimizationMode::SCG;
    config.hyperparameter_objective =
        gpr::HyperparameterObjectiveMode::LOCAL_LOO;
    gpr::io::applyNebConfigFromCapnp(
        binary.getRoot<gpr::schema::InputParameters>(), config);
    EXPECT_EQ(config.hyperparameter_mode,
              gpr::HyperparameterOptimizationMode::INLA);
    EXPECT_EQ(config.hyperparameter_objective,
              gpr::HyperparameterObjectiveMode::NLML);
    EXPECT_TRUE(config.hyperparameter_objective_explicit);
}

TEST(TomlConfigLoader, RejectsEveryUnknownEnum)
{
    for (const char* text:
         {"[band]\nmode = 'gp_oie_typo'\n",
          "[acquisition]\nkind = 'tpe_typo'\n",
          "[uncertainty]\nmode = 'map_typo'\n",
          "[uncertainty]\nvariance_arm = 'none_typo'\n",
          "[gp]\nhyperparameter_mode = 'scg_typo'\n",
          "[gp]\nhyperparameter_objective = 'nlml_typo'\n",
          "[trust]\nmetric = 'emd_typo'\n",
          "[oracle.metatomic]\nso3_policy = 'adaptive_typo'\n"}) {
        SCOPED_TRACE(text);
        const auto path = writeTempToml(text);
        capnp::MallocMessageBuilder message;
        EXPECT_THROW(gpr::io::loadInputParametersFromToml(path, message),
                     std::invalid_argument);
        std::remove(path.c_str());
    }
}

TEST(TomlConfigLoader, RejectsIncompatibleTypesAndIntegerOverflow)
{
    for (const char* text:
         {"band = 'invalid'\n", "[band]\nmmf = 1\n", "[band]\nnimages = 2.5\n",
          "[band]\nnimages = 4294967296\n", "[band]\nclimbing_image = 'true'\n",
          "[band]\nmode = 1\n", "[run]\nseed = -1\n",
          "[run]\nseed = 4294967296\n"}) {
        SCOPED_TRACE(text);
        const auto path = writeTempToml(text);
        capnp::MallocMessageBuilder message;
        EXPECT_THROW(gpr::io::loadInputParametersFromToml(path, message),
                     std::invalid_argument);
        std::remove(path.c_str());
    }
}

TEST(TomlConfigLoader, RejectsUnknownKeysAtEveryFixedSchemaLevel)
{
    const std::pair<const char*, const char*> cases[] = {
        {"unexpected = true\n", "unexpected"},
        {"[band]\nmax_iteration = 3\n", "band.max_iteration"},
        {"[band.lbfgs]\nmax_moves = 0.1\n", "band.lbfgs.max_moves"},
        {"[band.mmf]\nmax_phase = 2\n", "band.mmf.max_phase"},
        {"[gp]\nnoise_variance = 1e-6\n", "gp.noise_variance"},
        {"[gp.hssvd]\nuse_solvers = true\n", "gp.hssvd.use_solvers"},
        {"[uncertainty]\nrff_feature = 4\n", "uncertainty.rff_feature"},
        {"[acquisition]\noie_eval = 1\n", "acquisition.oie_eval"},
        {"[trust]\nadaptive_a = 1.0\n", "trust.adaptive_a"},
        {"[oracle]\npotentials = 'morse'\n", "oracle.potentials"},
        {"[oracle.metatomic]\nrotation = 8\n", "oracle.metatomic.rotation"},
        {"[run]\nreactants = 'a.con'\n", "run.reactants"},
        {"[linalg]\nthread = 2\n", "linalg.thread"}};
    for (const auto& [text, key]: cases) {
        SCOPED_TRACE(text);
        const auto path = writeTempToml(text);
        capnp::MallocMessageBuilder message;
        try {
            gpr::io::loadInputParametersFromToml(path, message);
            ADD_FAILURE() << "the unknown key was accepted";
        } catch (const std::invalid_argument& error) {
            EXPECT_EQ(
                std::string(error.what())
                    .find(std::string("Unknown configuration key: ") + key),
                0u);
        }
        std::remove(path.c_str());
    }
}

TEST(TomlConfigLoader, UnknownKeysSuggestTheClosestKnownKey)
{
    const auto path = writeTempToml("[band]\nmax_iteration = 3\n");
    capnp::MallocMessageBuilder message;
    try {
        gpr::io::loadInputParametersFromToml(path, message);
        ADD_FAILURE() << "the unknown key was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(),
                     "Unknown configuration key: band.max_iteration; "
                     "did you mean 'max_iterations'?");
    }
    std::remove(path.c_str());
}

TEST(TomlConfigLoader, UnknownKeysSuggestAcrossALengthScaledDistance)
{
    // spring_constant_xxxx is four edits from spring_constant_min and five
    // from spring_constant. A fixed limit of three drops the hint. One edit
    // per three characters of the shorter spelling (19 / 3 = 6) keeps it.
    const auto path = writeTempToml("[band]\nspring_constant_xxxx = 1\n");
    capnp::MallocMessageBuilder message;
    try {
        gpr::io::loadInputParametersFromToml(path, message);
        ADD_FAILURE() << "the unknown key was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(),
                     "Unknown configuration key: band.spring_constant_xxxx; "
                     "did you mean 'spring_constant_min'?");
    }
    std::remove(path.c_str());
}

TEST(TomlConfigLoader, AcceptsTheRepresentativeFuzzSeed)
{
    // The seed sets every fixed table. If the loader rejected one of its keys,
    // most inputs that the fuzzer derives from the seed would stop there.
    capnp::MallocMessageBuilder message;
    EXPECT_NO_THROW(gpr::io::loadInputParametersFromToml(
        "tests/fuzz/corpus/toml/representative", message));
}

TEST(TomlConfigLoader, RejectsTheOutOfRangeFloatSeedWithATypedError)
{
    // The value of nimages lies beyond the range of int64_t, where converting
    // a double to an integer is undefined, so the loader must reject it before
    // any conversion.
    capnp::MallocMessageBuilder message;
    try {
        gpr::io::loadInputParametersFromToml(
            "tests/fuzz/corpus/toml/out-of-range-float", message);
        ADD_FAILURE() << "the out-of-range value was accepted";
    } catch (const gpr::io::ConfigValueRangeError& error) {
        EXPECT_EQ(error.key(), "nimages");
        EXPECT_EQ(error.reason(),
                  gpr::io::ConfigValueRangeError::Reason::OutOfRange);
        EXPECT_STREQ(
            error.what(),
            "Out-of-range value for integer configuration key: nimages");
    } catch (const std::exception& error) {
        ADD_FAILURE() << "untyped error: " << error.what();
    }
}

TEST(TomlConfigLoader, IntegerKeysTakeWholeFloatsUpToTheirBounds)
{
    const std::pair<const char*, int32_t> images[] = {
        {"2147483647.0", std::numeric_limits<int32_t>::max()},
        {"-2147483648.0", std::numeric_limits<int32_t>::min()},
        {"7.0", 7}};
    for (const auto& [text, expected]: images) {
        SCOPED_TRACE(text);
        const auto path =
            writeTempToml(std::string("[band]\nnimages = ") + text + "\n");
        capnp::MallocMessageBuilder message;
        ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(path, message));
        std::remove(path.c_str());
        EXPECT_EQ(message.getRoot<gpr::schema::InputParameters>()
                      .asReader()
                      .getMethod()
                      .getNeb()
                      .getNImages(),
                  expected);
    }
    // 9223372036854774784 and 18446744073709549568 are the largest binary64
    // values below 2^63 and 2^64.
    const auto path = writeTempToml(
        "[band.mmf]\nmax_steps = -9223372036854775808.0\n"
        "ci_stability_count = 9223372036854774784.0\n"
        "[band.lbfgs]\nsketch_seed = 18446744073709549568.0\n"
        "[run]\nseed = 4294967295.0\n"
        "[oracle.parameters.metatomic]\n"
        "n_symmetry_rotations = 9223372036854774784.0\n");
    capnp::MallocMessageBuilder message;
    ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(path, message));
    std::remove(path.c_str());
    const auto params =
        message.getRoot<gpr::schema::InputParameters>().asReader();
    const auto neb = params.getMethod().getNeb();
    EXPECT_EQ(neb.getMmf().getMaxSteps(), std::numeric_limits<int64_t>::min());
    EXPECT_EQ(neb.getMmf().getCiStabilityCount(), 9223372036854774784);
    EXPECT_EQ(neb.getLbfgs().getSketchSeed(), 18446744073709549568u);
    EXPECT_EQ(params.getSeed(), std::numeric_limits<uint32_t>::max());
    EXPECT_EQ(
        params.getPotentialConfig().getMetatomic().getNSymmetryRotations(),
        9223372036854774784);
}

TEST(TomlConfigLoader, IntegerKeysRejectNumbersTheyCannotHold)
{
    using Reason = gpr::io::ConfigValueRangeError::Reason;
    const struct {
        const char* text;
        const char* key;
        Reason reason;
    } cases[] = {
        {"[band]\nnimages = 2147483648.0\n", "nimages", Reason::OutOfRange},
        {"[band]\nnimages = -2147483649.0\n", "nimages", Reason::OutOfRange},
        {"[band]\nnimages = 4294967296\n", "nimages", Reason::OutOfRange},
        {"[band]\nnimages = 7.5\n", "nimages", Reason::NotIntegral},
        {"[band]\nnimages = inf\n", "nimages", Reason::NotFinite},
        {"[band]\nnimages = -inf\n", "nimages", Reason::NotFinite},
        {"[band]\nnimages = nan\n", "nimages", Reason::NotFinite},
        {"[run]\nseed = -1.0\n", "seed", Reason::OutOfRange},
        {"[run]\nseed = -0.5\n", "seed", Reason::NotIntegral},
        {"[band.mmf]\nmax_steps = 9223372036854775808.0\n", "max_steps",
         Reason::OutOfRange},
        {"[band.mmf]\nmax_steps = -9223372036854777856.0\n", "max_steps",
         Reason::OutOfRange},
        {"[band.lbfgs]\nsketch_seed = 18446744073709551616.0\n", "sketch_seed",
         Reason::OutOfRange},
        {"[band.lbfgs]\nsketch_seed = -1\n", "sketch_seed", Reason::OutOfRange},
        {"[oracle.parameters.metatomic]\n"
         "n_symmetry_rotations = 9223372036854775808.0\n",
         "n_symmetry_rotations", Reason::OutOfRange},
        {"[oracle.parameters.metatomic]\nn_symmetry_rotations = 1.5\n",
         "n_symmetry_rotations", Reason::NotIntegral}};
    for (const auto& [text, key, reason]: cases) {
        SCOPED_TRACE(text);
        const auto path = writeTempToml(text);
        capnp::MallocMessageBuilder message;
        try {
            gpr::io::loadInputParametersFromToml(path, message);
            ADD_FAILURE() << "the value was accepted";
        } catch (const gpr::io::ConfigValueRangeError& error) {
            EXPECT_EQ(error.key(), key);
            EXPECT_EQ(error.reason(), reason);
        } catch (const std::exception& error) {
            ADD_FAILURE() << "untyped error: " << error.what();
        }
        std::remove(path.c_str());
    }
}

// A potential table is applied through the dynamic schema, so an integer
// node has to be judged against the destination field. 2^53+1 is a TOML
// integer that binary64 cannot hold, and 2^31 does not fit in Int32.
TEST(TomlConfigLoader, PotentialScalarsRespectTheDestinationField)
{
    const auto accepted = writeTempToml(
        "[oracle.parameters.metatomic]\n"
        "uncertainty_threshold = 1\n"
        "intraop_threads = 2\n");
    capnp::MallocMessageBuilder accepted_message;
    ASSERT_NO_THROW(
        gpr::io::loadInputParametersFromToml(accepted, accepted_message));
    std::remove(accepted.c_str());
    const auto stored =
        accepted_message.getRoot<gpr::schema::InputParameters>().asReader();
    EXPECT_DOUBLE_EQ(
        stored.getPotentialConfig().getMetatomic().getUncertaintyThreshold(),
        1.0);
    EXPECT_EQ(stored.getPotentialConfig().getMetatomic().getIntraopThreads(),
              2);

    const auto rounded = writeTempToml(
        "[oracle.parameters.metatomic]\n"
        "uncertainty_threshold = 9007199254740993\n");
    capnp::MallocMessageBuilder rounded_message;
    EXPECT_THROW(gpr::io::loadInputParametersFromToml(rounded, rounded_message),
                 std::invalid_argument);
    std::remove(rounded.c_str());

    const auto overflow = writeTempToml(
        "[oracle.parameters.metatomic]\n"
        "intraop_threads = 2147483648\n");
    capnp::MallocMessageBuilder overflow_message;
    try {
        gpr::io::loadInputParametersFromToml(overflow, overflow_message);
        ADD_FAILURE() << "the value was accepted";
    } catch (const gpr::io::ConfigValueRangeError& error) {
        EXPECT_EQ(error.key(), "intraop_threads");
        EXPECT_EQ(error.reason(),
                  gpr::io::ConfigValueRangeError::Reason::OutOfRange);
    } catch (const std::exception& error) {
        ADD_FAILURE() << "untyped error: " << error.what();
    }
    std::remove(overflow.c_str());
}

TEST(TomlConfigLoader, LocalLooUsesTheLocalObjectiveAndRunAcceptsIntegerForce)
{
    const auto path = writeTempToml(
        "[gp]\nhyperparameter_objective = 'local-loo'\n"
        "[band]\nconverged_force = 0.5\n"
        "[run]\nconverged_force = 1\n");
    capnp::MallocMessageBuilder message;
    gpr::io::loadInputParametersFromToml(path, message);
    std::remove(path.c_str());
    gpr::neb::GPNEBConfig neb;
    gpr::io::applyNebConfigFromCapnp(
        message.getRoot<gpr::schema::InputParameters>().asReader(), neb);
    EXPECT_EQ(neb.hyperparameter_objective,
              gpr::HyperparameterObjectiveMode::LOCAL_LOO);
    EXPECT_DOUBLE_EQ(neb.conv_tol, 1.0);
}

TEST(TomlConfigLoader, UnifiedReaderPreservesBinaryAndTomlValues)
{
    const std::string contents =
        "[band]\nnimages = 17\nspring_constant = 7.25\n"
        "[oracle.metatomic]\nso3_policy = 'AlWaYs'\n"
        "[run]\nreactant = 'input-a.con'\n";
    const auto temporary = writeTempToml(contents);
    const auto toml_path = temporary + ".ToMl";
    std::filesystem::rename(temporary, toml_path);
    gpr::io::UnifiedConfigMessage text(toml_path);
    capnp::MallocMessageBuilder copy;
    copy.setRoot(text.reader());
    auto words = capnp::messageToFlatArray(copy);
    const auto bytes = words.asBytes();
    const auto binary_path = writeTempToml("");
    {
        std::ofstream output(binary_path, std::ios::binary);
        output.write(reinterpret_cast<const char*>(bytes.begin()),
                     bytes.size());
        ASSERT_TRUE(output);
    }
    gpr::io::UnifiedConfigMessage binary(binary_path);
    for (const auto* message: {&text, &binary}) {
        const auto reader = message->reader();
        EXPECT_EQ(reader.getMethod().getNeb().getNImages(), 17);
        EXPECT_DOUBLE_EQ(reader.getMethod().getNeb().getSpringConstant(), 7.25);
        EXPECT_EQ(std::string(reader.getReactant().cStr()), "input-a.con");
        EXPECT_EQ(reader.getMetatomic().getSo3Policy(),
                  gpr::schema::MetatomicSo3Policy::ALWAYS);
    }
    std::remove(toml_path.c_str());
    std::remove(binary_path.c_str());
}

TEST(TomlConfigLoader, UnifiedDimerUsesCanonicalDefaultsAndTomlGpOverrides)
{
    const auto temporary = writeTempToml(
        "[gp]\ngp_sigma2 = 0.0007\njitter_sigma2 = 0.0008\n"
        "noise_sigma2 = 0.0009\nmax_iter = 321\n"
        "tol_func = 0.002\ntol_sol = 0.003\n");
    const auto toml_path = temporary + ".toml";
    std::filesystem::rename(temporary, toml_path);

    gpr::io::UnifiedConfigMessage message(toml_path,
                                          gpr::io::UnifiedConfigMethod::Dimer);
    gpr::InputParameters actual;
    ASSERT_NO_THROW(
        gpr::io::applyDimerConfigFromCapnp(message.reader(), actual));
    std::remove(toml_path.c_str());

    gpr::InputParameters expected;
    gpr::applyGprdDimerDefaults(expected);
    EXPECT_DOUBLE_EQ(actual.actdist_fro.value, expected.actdist_fro.value);
    EXPECT_DOUBLE_EQ(actual.dimer_sep.value, expected.dimer_sep.value);
    EXPECT_EQ(actual.num_bigiter.value, expected.num_bigiter.value);
    EXPECT_EQ(actual.num_iter.value, expected.num_iter.value);
    EXPECT_DOUBLE_EQ(actual.T_dimer.value, expected.T_dimer.value);
    EXPECT_DOUBLE_EQ(actual.gp_sigma2.value, 0.0007);
    EXPECT_DOUBLE_EQ(actual.jitter_sigma2.value, 0.0008);
    EXPECT_DOUBLE_EQ(actual.sigma2.value, 0.0009);
    EXPECT_EQ(actual.max_iter.value, 321);
    EXPECT_DOUBLE_EQ(actual.tolerance_func.value, 0.002);
    EXPECT_DOUBLE_EQ(actual.tolerance_sol.value, 0.003);
    EXPECT_DOUBLE_EQ(actual.lambda.value, expected.lambda.value);
    EXPECT_EQ(actual.es_half_life.value, expected.es_half_life.value);
}

TEST(TomlConfigLoader, ExplicitZeroAndOmissionSurviveBinarySerialization)
{
    const auto path = writeTempToml(
        "[gp]\ngp_sigma2 = 0.0\nnoise_sigma2 = 0.0002\n"
        "max_iter = 25\ntol_func = 0.0003\n");
    capnp::MallocMessageBuilder message;
    gpr::io::loadInputParametersFromToml(path, message);
    std::remove(path.c_str());
    const auto words = capnp::messageToFlatArray(message);
    capnp::FlatArrayMessageReader binary(words.asPtr());
    for (const auto reader:
         {message.getRoot<gpr::schema::InputParameters>().asReader(),
          binary.getRoot<gpr::schema::InputParameters>()}) {
        gpr::InputParameters parameters;
        parameters.gp_sigma2.value = 0.125;
        parameters.jitter_sigma2.value = 0.25;
        parameters.sigma2.value = 0.5;
        parameters.max_iter.value = 40;
        parameters.tolerance_func.value = 0.75;
        parameters.tolerance_sol.value = 1.0;
        gpr::io::readGpInitializationOverrides(reader).apply(parameters);
        EXPECT_DOUBLE_EQ(parameters.gp_sigma2.value, 0.0);
        EXPECT_DOUBLE_EQ(parameters.jitter_sigma2.value, 0.25);
        EXPECT_DOUBLE_EQ(parameters.sigma2.value, 0.0002);
        EXPECT_EQ(parameters.max_iter.value, 25);
        EXPECT_DOUBLE_EQ(parameters.tolerance_func.value, 0.0003);
        EXPECT_DOUBLE_EQ(parameters.tolerance_sol.value, 1.0);
    }
}

TEST(TomlConfigLoader, BinaryWithoutInitializationPresenceKeepsCallerDefaults)
{
    capnp::MallocMessageBuilder message;
    auto root = message.initRoot<gpr::schema::InputParameters>();
    root.getMethod().initNeb();
    root.getGpr().setGpSigma2(0.25);
    root.getOptimizer().setMaxIter(9);
    gpr::InputParameters parameters;
    parameters.gp_sigma2.value = 0.125;
    parameters.max_iter.value = 40;
    gpr::io::readGpInitializationOverrides(root.asReader()).apply(parameters);
    EXPECT_DOUBLE_EQ(parameters.gp_sigma2.value, 0.125);
    EXPECT_EQ(parameters.max_iter.value, 40);
}

#ifdef __linux__
TEST(TomlConfigLoader, MalformedBinaryReleasesDescriptorsAndMappings)
{
    const auto path = writeTempToml("");
    const std::array<uint32_t, 2> truncated_segment = {0, 1024};
    {
        std::ofstream output(path, std::ios::binary);
        output.write(reinterpret_cast<const char*>(truncated_segment.data()),
                     sizeof(truncated_segment));
    }
    const auto descriptors = [] {
        std::size_t count = 0;
        for (const auto& entry:
             std::filesystem::directory_iterator("/proc/self/fd")) {
            (void)entry;
            ++count;
        }
        return count;
    };
    const auto mappings = [&] {
        std::ifstream input("/proc/self/maps");
        std::string line;
        std::size_t count = 0;
        while (std::getline(input, line)) {
            if (line.find(path) != std::string::npos) ++count;
        }
        return count;
    };
    const auto initial_descriptors = descriptors();
    const auto initial_mappings = mappings();
    for (int attempt = 0; attempt < 16; ++attempt) {
        EXPECT_ANY_THROW({ gpr::io::UnifiedConfigMessage message(path); });
    }
    EXPECT_EQ(descriptors(), initial_descriptors);
    EXPECT_EQ(mappings(), initial_mappings);
    std::remove(path.c_str());
}
#endif

// The binary message carries the worker count and training product.
TEST(TomlConfigLoader, LinalgTableReachesTheNebAndDriverConfigs)
{
    const auto path = writeTempToml(
        "[linalg]\nthreads = 4\n"
        "training_product = 'scheme2:int8:moduli=14'\n");
    capnp::MallocMessageBuilder message;
    gpr::io::loadInputParametersFromToml(path, message);
    std::remove(path.c_str());
    const auto words = capnp::messageToFlatArray(message);
    capnp::FlatArrayMessageReader binary(words.asPtr());
    const auto reader = binary.getRoot<gpr::schema::InputParameters>();
    EXPECT_EQ(reader.getSchemaVersion(), gpr::schema::CURRENT_SCHEMA_VERSION);
    gpr::neb::GPNEBConfig neb;
    gpr::io::applyNebConfigFromCapnp(reader, neb);
    EXPECT_EQ(reader.getLinearAlgebra().getMode(),
              gpr::schema::LinalgMode::REPRODUCIBLE);
    gpr::io::NebDriverConfig driver;
    gpr::io::applyDriverConfigFromCapnp(reader, driver);
    EXPECT_EQ(driver.linalg_threads, 4);
    EXPECT_EQ(driver.training_product_library, "scheme2:int8:moduli=14");
}

TEST(TomlConfigLoader, OmittedLinalgTableKeepsTheWireDefault)
{
    const auto path = writeTempToml("[band]\nnimages = 5\n");
    capnp::MallocMessageBuilder message;
    gpr::io::loadInputParametersFromToml(path, message);
    std::remove(path.c_str());
    const auto reader =
        message.getRoot<gpr::schema::InputParameters>().asReader();
    gpr::neb::GPNEBConfig neb;
    gpr::io::applyNebConfigFromCapnp(reader, neb);
    EXPECT_EQ(reader.getLinearAlgebra().getMode(),
              gpr::schema::LinalgMode::REPRODUCIBLE);
    gpr::io::NebDriverConfig driver;
    gpr::io::applyDriverConfigFromCapnp(reader, driver);
    EXPECT_EQ(driver.linalg_threads, 0);
    EXPECT_TRUE(driver.training_product_library.empty());
}

TEST(TomlConfigLoader, RejectsReservedWireModeBeforeApplyingSettings)
{
    capnp::MallocMessageBuilder message;
    auto input = message.initRoot<gpr::schema::InputParameters>();
    input.initMethod().initNeb().setNImages(19);
    input.initLinearAlgebra().setMode(gpr::schema::LinalgMode::LIBRARY);
    gpr::neb::GPNEBConfig neb;
    gpr::io::NebDriverConfig driver;
    driver.n_images = 7;
    driver.potential = "untouched";
    EXPECT_THROW(gpr::io::applyNebConfigFromCapnp(input.asReader(), neb),
                 std::invalid_argument);
    EXPECT_THROW(gpr::io::applyDriverConfigFromCapnp(input.asReader(), driver),
                 std::invalid_argument);
    EXPECT_EQ(driver.n_images, 7);
    EXPECT_EQ(driver.potential, "untouched");
}

TEST(TomlConfigLoader, RejectsLinalgModeAndNonPositiveThreads)
{
    for (const char* text:
         {"[linalg]\nmode = 'fastest'\n", "[linalg]\nmode = 'library'\n",
          "[linalg]\nmode = 'reproducible'\n", "[linalg]\nthreads = 0\n"}) {
        SCOPED_TRACE(text);
        const auto path = writeTempToml(text);
        capnp::MallocMessageBuilder message;
        EXPECT_THROW(gpr::io::loadInputParametersFromToml(path, message),
                     std::invalid_argument);
        std::remove(path.c_str());
    }
}

// A message written by a newer schema is refused rather than read with
// its new fields silently dropped.
TEST(UnifiedConfigMessage, RefusesANewerSchemaVersion)
{
    capnp::MallocMessageBuilder message;
    auto root = message.initRoot<gpr::schema::InputParameters>();
    root.setSchemaVersion(gpr::schema::CURRENT_SCHEMA_VERSION + 1);
    root.getMethod().initNeb();
    const auto words = capnp::messageToFlatArray(message);
    const auto bytes = words.asBytes();
    const auto path = writeTempToml("");
    {
        std::ofstream output(path, std::ios::binary);
        output.write(reinterpret_cast<const char*>(bytes.begin()),
                     bytes.size());
        ASSERT_TRUE(output);
    }
    try {
        gpr::io::UnifiedConfigMessage reader(path);
        ADD_FAILURE() << "a newer schema version was accepted";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("schema version"),
                  std::string::npos)
            << error.what();
    }
    std::remove(path.c_str());
}

// A message from before schemaVersion existed reads as version 1.
TEST(UnifiedConfigMessage, AcceptsAMessageWithoutASchemaVersion)
{
    capnp::MallocMessageBuilder message;
    message.initRoot<gpr::schema::InputParameters>().getMethod().initNeb();
    const auto words = capnp::messageToFlatArray(message);
    const auto bytes = words.asBytes();
    const auto path = writeTempToml("");
    {
        std::ofstream output(path, std::ios::binary);
        output.write(reinterpret_cast<const char*>(bytes.begin()),
                     bytes.size());
        ASSERT_TRUE(output);
    }
    gpr::io::UnifiedConfigMessage reader(path);
    EXPECT_EQ(reader.reader().getSchemaVersion(), 1);
    std::remove(path.c_str());
}

// The gprd_params.capnp revisions with the current field numbers wrote roots
// of 6 data words and 10 pointers, as input/capnp_params.bin has, then 6 and
// 14, 7 and 14, as bench_data/petmad/d016_params.bin has, and the current 7
// and 15. Those roots are dimer input. A root between them, such as 7 and
// 10, came from no revision. The revision that numbered pruning @13 wrote 6
// and 9, which the current numbers would misread. Those roots and the others
// outside the range are refused with their size.
TEST(UnifiedConfigMessage, ReadsTheGprdParamsRootsAsLegacyDimerInput)
{
    {
        gpr::io::UnifiedConfigMessage shipped(
            "bench_data/petmad/d016_params.bin");
        EXPECT_EQ(shipped.reader().getSchemaVersion(),
                  gpr::schema::CURRENT_SCHEMA_VERSION);
        EXPECT_DOUBLE_EQ(
            shipped.reader().getMethod().getDimer().getActdistFro(), 30.3);
    }
    capnp::MallocMessageBuilder content;
    auto legacy = content.initRoot<::InputParameters>();
    legacy.getProblem().setActdistFro(4.25);
    legacy.initRunSelector().setIDist(7);
    for (const auto& [data_words, pointers]:
         {std::pair<std::uint16_t, std::uint16_t>{6, 10},
          {6, 14},
          {7, 14},
          {7, 15}}) {
        const auto path = writeRootOfSize(content, data_words, pointers);
        {
            gpr::io::UnifiedConfigMessage reader(path);
            EXPECT_TRUE(reader.reader().getMethod().isDimer());
            EXPECT_DOUBLE_EQ(
                reader.reader().getMethod().getDimer().getActdistFro(), 4.25)
                << data_words << " data words, " << pointers << " pointers";
            EXPECT_EQ(reader.reader().getRunSelector().getIDist(), 7)
                << data_words << " data words, " << pointers << " pointers";
        }
        std::remove(path.c_str());
    }
    for (const auto& [data_words, pointers]:
         {std::pair<std::uint16_t, std::uint16_t>{6, 11},
          {6, 12},
          {6, 13},
          {6, 15},
          {7, 10},
          {7, 11},
          {7, 12},
          {7, 13},
          {6, 9},
          {5, 10},
          {5, 9},
          {7, 16},
          {8, 15},
          {8, 16},
          {8, 10},
          {5, 15}}) {
        const auto path = writeRootOfSize(content, data_words, pointers);
        const auto error = loadError(path);
        const auto shape = "Cap'n Proto root of " + std::to_string(data_words) +
                           " data words and " + std::to_string(pointers) +
                           " pointers " + kNoRevision;
        EXPECT_NE(error.find(shape), std::string::npos)
            << data_words << " data words, " << pointers << " pointers gave \""
            << error << "\"";
        EXPECT_NE(error.find("gprd_params.capnp roots have 6 data words and 10 "
                             "pointers, 6 data words and 14 pointers, 7 data "
                             "words and 14 pointers or 7 data words and 15 "
                             "pointers"),
                  std::string::npos)
            << data_words << " data words, " << pointers << " pointers gave \""
            << error << "\"";
        std::remove(path.c_str());
    }
}

// params.capnp has had one data word in every revision, and from the 20
// pointers of its first up to the current 25. Those roots are read as
// params.capnp. A root with fewer pointers, or with another data section,
// is refused.
TEST(UnifiedConfigMessage, ReadsTheParamsRootsAsUnifiedInput)
{
    capnp::MallocMessageBuilder content;
    auto unified = content.initRoot<gpr::schema::InputParameters>();
    unified.setSeed(17);
    unified.initRunSelector().setIDist(5);
    unified.getMethod().initNeb().setNImages(9);
    for (const std::uint16_t pointers: {20, 21, 22, 23, 24, 25}) {
        const auto path = writeRootOfSize(content, 1, pointers);
        {
            gpr::io::UnifiedConfigMessage reader(path);
            EXPECT_EQ(reader.reader().getSeed(), 17u)
                << "1 data word, " << pointers << " pointers";
            EXPECT_EQ(reader.reader().getRunSelector().getIDist(), 5)
                << "1 data word, " << pointers << " pointers";
            EXPECT_TRUE(reader.reader().getMethod().isNeb())
                << "1 data word, " << pointers << " pointers";
            EXPECT_EQ(reader.reader().getMethod().getNeb().getNImages(), 9)
                << "1 data word, " << pointers << " pointers";
        }
        std::remove(path.c_str());
    }
    for (const auto& [data_words, pointers]:
         {std::pair<std::uint16_t, std::uint16_t>{1, 19},
          {1, 16},
          {0, 20},
          {2, 20},
          {2, 23},
          {50, 22}}) {
        const auto path = writeRootOfSize(content, data_words, pointers);
        const auto error = loadError(path);
        EXPECT_NE(error.find(kNoRevision), std::string::npos)
            << data_words << " data words, " << pointers << " pointers gave \""
            << error << "\"";
        std::remove(path.c_str());
    }
}

// A newer params.capnp writer appends to the current root, so a root at
// least that large reaches the schemaVersion check. A root with no data word
// cannot hold schemaVersion and is refused, not read as version 1.
TEST(UnifiedConfigMessage, ChecksTheSchemaVersionOfANewerParamsRoot)
{
    capnp::MallocMessageBuilder content;
    content.initRoot<gpr::schema::InputParameters>().setSchemaVersion(
        gpr::schema::CURRENT_SCHEMA_VERSION + 1);
    for (const auto& [data_words, pointers]:
         {std::pair<std::uint16_t, std::uint16_t>{1, 25},
          {1, 40},
          {2, 25},
          {2, 40}}) {
        const auto path = writeRootOfSize(content, data_words, pointers);
        const auto error = loadError(path);
        EXPECT_NE(error.find("schema version"), std::string::npos)
            << data_words << " data words, " << pointers << " pointers gave \""
            << error << "\"";
        std::remove(path.c_str());
    }
    for (const std::uint16_t pointers: {24, 25}) {
        const auto path = writeRootOfSize(content, 0, pointers);
        const auto error = loadError(path);
        EXPECT_NE(error.find(kNoRevision), std::string::npos)
            << "0 data words, " << pointers << " pointers gave \"" << error
            << "\"";
        std::remove(path.c_str());
    }
}

// A known schema version wrote one of the roots above. A larger root
// stamped with such a version matches no revision: 1 data word and 26
// pointers, 2 data words and 25 pointers, and one of those per version
// this build knows. A newer version still reaches the schema version check.
TEST(UnifiedConfigMessage, RejectsOversizedRootsStampedWithAKnownSchemaVersion)
{
    capnp::MallocMessageBuilder content;
    content.initRoot<gpr::schema::InputParameters>().getMethod().initNeb();
    for (std::uint16_t version = 1;
         version <= gpr::schema::CURRENT_SCHEMA_VERSION; ++version) {
        content.getRoot<gpr::schema::InputParameters>().setSchemaVersion(
            version);
        for (const auto& [data_words, pointers]:
             {std::pair<std::uint16_t, std::uint16_t>{1, 26}, {2, 25}}) {
            const auto path = writeRootOfSize(content, data_words, pointers);
            const auto error = loadError(path);
            const auto shape =
                "Cap'n Proto root of " + std::to_string(data_words) +
                (data_words == 1 ? " data word and " : " data words and ") +
                std::to_string(pointers) + " pointers";
            EXPECT_NE(error.find(shape), std::string::npos)
                << data_words << " data words, " << pointers
                << " pointers, schema version " << version << " gave \""
                << error << "\"";
            EXPECT_NE(error.find("schema version " + std::to_string(version)),
                      std::string::npos)
                << data_words << " data words, " << pointers
                << " pointers, schema version " << version << " gave \""
                << error << "\"";
            EXPECT_NE(error.find(kNoRevision), std::string::npos)
                << data_words << " data words, " << pointers
                << " pointers, schema version " << version << " gave \""
                << error << "\"";
            std::remove(path.c_str());
        }
    }
}

// A message of another struct is refused with the size of its root.
TEST(UnifiedConfigMessage, RefusesARootOfAnotherStruct)
{
    capnp::MallocMessageBuilder message;
    message.initRoot<gpr::schema::RunSelector>().setIDist(3);
    const auto path = writeMessage(message);
    const auto error = loadError(path);
    EXPECT_NE(error.find("Cap'n Proto root of 1 data word and 1 pointer " +
                         std::string(kNoRevision)),
              std::string::npos)
        << "1 data word, 1 pointer gave \"" << error << "\"";
    std::remove(path.c_str());
}

#ifdef GPR_SCHEMA_HAS_MORSE_CONFIG
TEST(TomlConfigLoader, CarriesCanonicalPotentialSettingsThroughTheBinaryMessage)
{
    const auto path = writeTempToml(
        "[oracle]\npotential = 'morse'\n"
        "[oracle.parameters.morse]\nde = 2.0\na = 0.8\nre = 3.1\ncutoff = "
        "5.0\n");
    capnp::MallocMessageBuilder message;
    gpr::io::loadInputParametersFromToml(path, message);
    const auto words = capnp::messageToFlatArray(message);
    capnp::FlatArrayMessageReader reader(words.asPtr());
    const auto params = reader.getRoot<gpr::schema::InputParameters>();
    ASSERT_TRUE(params.hasPotentialConfig());
    ASSERT_TRUE(params.getPotentialConfig().isMorse());
    const auto morse = params.getPotentialConfig().getMorse();
    EXPECT_DOUBLE_EQ(morse.getDe(), 2.0);
    EXPECT_DOUBLE_EQ(morse.getA(), 0.8);
    EXPECT_DOUBLE_EQ(morse.getRe(), 3.1);
    EXPECT_DOUBLE_EQ(morse.getCutoff(), 5.0);
    std::remove(path.c_str());
}
#endif

TEST(TomlConfigLoader, IrcSaddleHessianIsMeasuredUnlessModel)
{
    const auto measured_path =
        writeTempToml("[band]\nirc_saddle_hessian = \"measured\"\n");
    capnp::MallocMessageBuilder measured_message;
    ASSERT_NO_THROW(
        gpr::io::loadInputParametersFromToml(measured_path, measured_message));
    std::remove(measured_path.c_str());
    gpr::io::NebDriverConfig measured;
    gpr::io::applyDriverConfigFromCapnp(
        measured_message.getRoot<gpr::schema::InputParameters>(), measured);
    EXPECT_EQ(measured.irc_saddle_hessian, "measured");

    const auto model_path =
        writeTempToml("[band]\nirc_saddle_hessian = \"model\"\n");
    capnp::MallocMessageBuilder model_message;
    ASSERT_NO_THROW(
        gpr::io::loadInputParametersFromToml(model_path, model_message));
    std::remove(model_path.c_str());
    gpr::io::NebDriverConfig model;
    gpr::io::applyDriverConfigFromCapnp(
        model_message.getRoot<gpr::schema::InputParameters>(), model);
    EXPECT_EQ(model.irc_saddle_hessian, "model");

    const auto bad_path =
        writeTempToml("[band]\nirc_saddle_hessian = \"surrogate\"\n");
    capnp::MallocMessageBuilder bad_message;
    EXPECT_THROW(gpr::io::loadInputParametersFromToml(bad_path, bad_message),
                 std::invalid_argument);
    std::remove(bad_path.c_str());
}

TEST(TomlConfigLoader, RejectsUnknownNativeSettingsAndMultiplePotentialArms)
{
    for (const std::string text:
         {"[oracle.parameters.morse]\ncutof = 5.0\n",
          "[oracle.parameters.morse]\ncutoff = 'five'\n",
          "[oracle.parameters.morse]\ncutoff = "
          "5.0\n[oracle.parameters.lj]\ncutoff = 4.0\n"}) {
        const auto path = writeTempToml(text);
        capnp::MallocMessageBuilder message;
        EXPECT_ANY_THROW(gpr::io::loadInputParametersFromToml(path, message));
        std::remove(path.c_str());
    }
}

TEST(TomlConfigLoader, ParsesRffFeaturesAutoAndRejectsNegativeIntegers)
{
    const auto ok_path = writeTempToml(
        "[uncertainty]\nrff_features = \"auto\"\nrff_force_tol_fraction = "
        "0.2\n");
    capnp::MallocMessageBuilder ok_message;
    ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(ok_path, ok_message));
    std::remove(ok_path.c_str());
    gpr::neb::GPNEBConfig neb;
    gpr::io::applyNebConfigFromCapnp(
        ok_message.getRoot<gpr::schema::InputParameters>(), neb);
    EXPECT_EQ(neb.rff_features, -1);
    EXPECT_DOUBLE_EQ(neb.rff_force_tol_fraction, 0.2);

    for (const std::string bad_text:
         {"[uncertainty]\nrff_features = -1\n",
          "[uncertainty]\nrff_features = -5\n",
          "[uncertainty]\nrff_features = \"bogus\"\n",
          "[uncertainty]\nrff_force_tol_fraction = 1.0\n",
          "[uncertainty]\nrff_force_tol_fraction = -0.1\n"}) {
        const auto bad_path = writeTempToml(bad_text);
        capnp::MallocMessageBuilder bad_message;
        EXPECT_THROW(
            gpr::io::loadInputParametersFromToml(bad_path, bad_message),
            std::invalid_argument)
            << bad_text;
        std::remove(bad_path.c_str());
    }
}

TEST(TomlConfigLoader, SchemaVersionBumpedToEightAndBackwardCompatibleThroughV4)
{
    EXPECT_EQ(gpr::schema::CURRENT_SCHEMA_VERSION, 8u);

    const auto path = writeTempToml(
        "[gp]\nuse_rigid_null_deflation = true\nprincipled_nugget = false\n");
    capnp::MallocMessageBuilder message;
    ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(path, message));
    std::remove(path.c_str());
    const auto reader =
        message.getRoot<gpr::schema::InputParameters>().asReader();
    EXPECT_EQ(reader.getSchemaVersion(), 8u);
    EXPECT_TRUE(reader.getGpr().getUseRigidNullDeflation());
    EXPECT_FALSE(reader.getHsSvd().getPrincipledNugget());

    // Older messages (v3 and v4, before useRigidNullDeflation was claimed at
    // v6) still load cleanly and default useRigidNullDeflation to false.
    for (const uint16_t older_version: {uint16_t{3}, uint16_t{4}}) {
        capnp::MallocMessageBuilder old_msg;
        auto old_root = old_msg.initRoot<gpr::schema::InputParameters>();
        old_root.setSchemaVersion(older_version);
        old_root.getMethod().initNeb();
        const auto words = capnp::messageToFlatArray(old_msg);
        const auto bytes = words.asBytes();
        const auto old_path = writeTempToml("");
        {
            std::ofstream out(old_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(bytes.begin()),
                      bytes.size());
            ASSERT_TRUE(out);
        }
        gpr::io::UnifiedConfigMessage loaded(old_path);
        std::remove(old_path.c_str());
        EXPECT_EQ(loaded.reader().getSchemaVersion(), older_version);
        EXPECT_FALSE(loaded.reader().getGpr().getUseRigidNullDeflation());
    }

    // A message newer than currentSchemaVersion must be rejected.
    {
        capnp::MallocMessageBuilder future_msg;
        auto future_root = future_msg.initRoot<gpr::schema::InputParameters>();
        future_root.setSchemaVersion(
            static_cast<uint16_t>(gpr::schema::CURRENT_SCHEMA_VERSION + 1u));
        future_root.getMethod().initNeb();
        const auto words = capnp::messageToFlatArray(future_msg);
        const auto bytes = words.asBytes();
        const auto future_path = writeTempToml("");
        {
            std::ofstream out(future_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(bytes.begin()),
                      bytes.size());
            ASSERT_TRUE(out);
        }
        EXPECT_THROW(gpr::io::UnifiedConfigMessage{future_path},
                     std::runtime_error);
        std::remove(future_path.c_str());
    }
}

TEST(TomlConfigLoader, RejectsRigidNullDeflationWithPrincipledNugget)
{
    // TOML parsing preserves use_rigid_null_deflation and principled_nugget so
    // CLI overrides can still disable --principled-nugget before validation;
    // materializing an un-overridden conflicting config must fail loudly.
    for (const std::string bad_text:
         {"[gp]\nuse_rigid_null_deflation = true\n",
          "[gp]\nuse_rigid_null_deflation = true\nprincipled_nugget = "
          "true\n"}) {
        const auto bad_path = writeTempToml(bad_text);
        capnp::MallocMessageBuilder bad_message;
        ASSERT_NO_THROW(
            gpr::io::loadInputParametersFromToml(bad_path, bad_message))
            << bad_text;
        std::remove(bad_path.c_str());
        const auto reader =
            bad_message.getRoot<gpr::schema::InputParameters>().asReader();
        EXPECT_TRUE(reader.getGpr().getUseRigidNullDeflation());
        EXPECT_TRUE(reader.getHsSvd().getPrincipledNugget());
        gpr::neb::GPNEBConfig bad_neb;
        EXPECT_THROW(gpr::io::applyNebConfigFromCapnp(reader, bad_neb),
                     std::invalid_argument)
            << bad_text;
        ASSERT_NO_THROW(gpr::io::applyNebConfigFromCapnp(
            reader, bad_neb, /*validate_rigid_deflation=*/false));
        EXPECT_TRUE(bad_neb.use_rigid_null_deflation);
        EXPECT_TRUE(bad_neb.principled_nugget);
    }

    const auto ok_path = writeTempToml(
        "[gp]\nuse_rigid_null_deflation = true\nprincipled_nugget = false\n");
    capnp::MallocMessageBuilder ok_message;
    ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(ok_path, ok_message));
    std::remove(ok_path.c_str());
    gpr::neb::GPNEBConfig neb;
#ifdef GPR_LINALG_SCALAPACK
    EXPECT_THROW(gpr::io::applyNebConfigFromCapnp(
                     ok_message.getRoot<gpr::schema::InputParameters>(), neb),
                 std::invalid_argument);
#else
    ASSERT_NO_THROW(gpr::io::applyNebConfigFromCapnp(
        ok_message.getRoot<gpr::schema::InputParameters>(), neb));
    EXPECT_TRUE(neb.use_rigid_null_deflation);
    EXPECT_FALSE(neb.principled_nugget);
#endif
}

TEST(TomlConfigLoader, CopiesStablePosteriorVarianceIntoGpnebConfig)
{
    {
        capnp::MallocMessageBuilder message;
        const auto path = writeTempToml("[uncertainty]\nmode = \"map\"\n");
        ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(path, message));
        std::remove(path.c_str());
        gpr::neb::GPNEBConfig neb;
        neb.stable_posterior_variance = true;
        gpr::io::applyNebConfigFromCapnp(
            message.getRoot<gpr::schema::InputParameters>(), neb);
        EXPECT_FALSE(neb.stable_posterior_variance);
    }
    {
        capnp::MallocMessageBuilder message;
        const auto path =
            writeTempToml("[uncertainty]\nstable_posterior_variance = true\n");
        ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(path, message));
        std::remove(path.c_str());
        const auto root =
            message.getRoot<gpr::schema::InputParameters>().asReader();
        EXPECT_TRUE(root.getUncertainty().getStablePosteriorVariance());
        gpr::neb::GPNEBConfig neb;
        gpr::io::applyNebConfigFromCapnp(root, neb);
        EXPECT_TRUE(neb.stable_posterior_variance);
    }
    const auto bad_path =
        writeTempToml("[uncertainty]\nstable_posterior_variance = 1.5\n");
    capnp::MallocMessageBuilder bad_message;
    EXPECT_ANY_THROW(
        gpr::io::loadInputParametersFromToml(bad_path, bad_message));
    std::remove(bad_path.c_str());
}

TEST(TomlConfigLoader, NewtonAgreementRejectsNegativeAndNonFinite)
{
    const auto expect_rejected = [](const char* text) {
        SCOPED_TRACE(text);
        const auto path = writeTempToml(text);
        capnp::MallocMessageBuilder message;
        try {
            gpr::io::loadInputParametersFromToml(path, message);
            ADD_FAILURE() << "the value was accepted";
        } catch (const std::invalid_argument& error) {
            EXPECT_STREQ(error.what(),
                         "band.lbfgs.newton_agreement must be finite and "
                         "non-negative");
        }
        std::remove(path.c_str());
    };
    expect_rejected("[band.lbfgs]\nnewton_agreement = -1\n");
    expect_rejected("[band.lbfgs]\nnewton_agreement = nan\n");

    const auto expect_accepted = [](const char* text, double expected) {
        SCOPED_TRACE(text);
        const auto path = writeTempToml(text);
        capnp::MallocMessageBuilder message;
        ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(path, message));
        std::remove(path.c_str());
        const auto agreement = message.getRoot<gpr::schema::InputParameters>()
                                   .asReader()
                                   .getMethod()
                                   .getNeb()
                                   .getLbfgs()
                                   .getNewtonAgreement();
        EXPECT_DOUBLE_EQ(agreement, expected);
        gpr::neb::GPNEBConfig config;
        ASSERT_NO_THROW(gpr::io::applyNebConfigFromCapnp(
            message.getRoot<gpr::schema::InputParameters>(), config));
        EXPECT_DOUBLE_EQ(config.lbfgs_newton_agreement, expected);
    };
    expect_accepted("[band.lbfgs]\nnewton_agreement = 0\n", 0.0);
    expect_accepted("[band.lbfgs]\nnewton_agreement = 1.25\n", 1.25);
}

TEST(TomlConfigLoader, NewtonAgreementRoundTrip)
{
    const auto path = writeTempToml(
        "[band.lbfgs]\nnewton_agreement = 0\n"
        "[band]\nnimages = 9\n");
    capnp::MallocMessageBuilder message;
    ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(path, message));
    std::remove(path.c_str());
    const auto root =
        message.getRoot<gpr::schema::InputParameters>().asReader();
    EXPECT_DOUBLE_EQ(root.getMethod().getNeb().getLbfgs().getNewtonAgreement(),
                     0.0);
    gpr::neb::GPNEBConfig config;
    config.lbfgs_newton_agreement = 9.0;
    ASSERT_NO_THROW(gpr::io::applyNebConfigFromCapnp(root, config));
    EXPECT_DOUBLE_EQ(config.lbfgs_newton_agreement, 0.0);
    EXPECT_EQ(root.getMethod().getNeb().getNImages(), 9);
}

// rgconf profile gpridgeLegacyToml is on the load path. Explicit aliases are
// applied from the detailed envelope. Profile defaults (hyperparameter
// workflow scg, linalg threads 1, potential arm lj) stay off the message
// when the job file omits them. Sentinels that rgconf stores as unset or
// zero stay on the gpridge wire. [oracle.parameters] is not a catalog table.
TEST(TomlConfigLoader, RgconfResolvesCanonicalDefaultsAndAliases)
{
    EXPECT_TRUE(gpr::io::rgconfBridgeActive());
    const auto path = writeTempToml(
        "[band]\n"
        "nimages = 8\n"
        "vibrational_stencil = \"vibrational\"\n"
        "spring_constant_min = -1\n"
        "reparam_tol = -1\n"
        "max_iterations = 0\n"
        "[band.lbfgs]\n"
        "newton_agreement = 1.25\n"
        "[uncertainty]\n"
        "rff_features = 0\n"
        "stable_posterior_variance = true\n"
        "[acquisition]\n"
        "three_phase_picker = false\n"
        "[gp]\n"
        "use_rigid_null_deflation = true\n"
        "[run]\n"
        "gp_init = \"seed.con\"\n");
    capnp::MallocMessageBuilder message;
    ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(path, message));
    std::remove(path.c_str());
    const auto reader =
        message.getRoot<gpr::schema::InputParameters>().asReader();
    EXPECT_EQ(reader.getSchemaVersion(), 8u);
    // Omitted oracle.potential keeps the schema default. The profile arm is
    // the same name, so this checks we did not write a different selection.
    EXPECT_EQ(std::string(reader.getPotential()), "lj");
    EXPECT_EQ(std::string(reader.getGpInit()), "seed.con");
    EXPECT_TRUE(reader.getGpr().getUseRigidNullDeflation());
    EXPECT_EQ(reader.getOptimizer().getWorkflowMode(),
              gpr::schema::HyperparameterWorkflowMode::INLA);
    EXPECT_FALSE(reader.getOptimizer().getWorkflowModeExplicit());
    const auto neb = reader.getMethod().getNeb();
    EXPECT_EQ(neb.getNImages(), 8);
    EXPECT_DOUBLE_EQ(neb.getSpringConstant(), 5.0);
    EXPECT_DOUBLE_EQ(neb.getSpringConstantMin(), -1.0);
    EXPECT_DOUBLE_EQ(neb.getReparamTol(), -1.0);
    EXPECT_EQ(neb.getMaxIterations(), 0);
    EXPECT_DOUBLE_EQ(neb.getLbfgs().getNewtonAgreement(), 1.25);
    EXPECT_FALSE(neb.getThreePhasePicker());
    EXPECT_EQ(neb.getVibrationalStencil(),
              gpr::schema::VibrationalStencil::VIBRATIONAL);
    EXPECT_EQ(reader.getUncertainty().getRffFeatures(), 0);
    EXPECT_TRUE(reader.getUncertainty().getStablePosteriorVariance());
    gpr::io::NebDriverConfig driver;
    ASSERT_NO_THROW(gpr::io::applyDriverConfigFromCapnp(reader, driver));
    EXPECT_EQ(driver.linalg_threads, 0);

#ifdef GPR_SCHEMA_HAS_MORSE_CONFIG
    const auto morse_path = writeTempToml(
        "[oracle]\npotential = 'morse'\n"
        "[oracle.parameters.morse]\nde = 1.5\na = 2.0\nre = 1.1\ncutoff = "
        "4.0\n");
    capnp::MallocMessageBuilder morse_message;
    ASSERT_NO_THROW(
        gpr::io::loadInputParametersFromToml(morse_path, morse_message));
    std::remove(morse_path.c_str());
    const auto morse_reader =
        morse_message.getRoot<gpr::schema::InputParameters>().asReader();
    ASSERT_TRUE(morse_reader.hasPotentialConfig());
    ASSERT_TRUE(morse_reader.getPotentialConfig().isMorse());
    EXPECT_DOUBLE_EQ(morse_reader.getPotentialConfig().getMorse().getDe(), 1.5);
    EXPECT_EQ(std::string(morse_reader.getPotential()), "morse");
#endif
}

TEST(TomlConfigLoader, BandVibrationalStencilLanczosRoundTrips)
{
    const auto path = writeTempToml("[band]\nvibrational_stencil = \"lanczos\"\n");
    capnp::MallocMessageBuilder message;
    ASSERT_NO_THROW(gpr::io::loadInputParametersFromToml(path, message));
    std::remove(path.c_str());
    const auto reader =
        message.getRoot<gpr::schema::InputParameters>().asReader();
    EXPECT_EQ(reader.getMethod().getNeb().getVibrationalStencil(),
              gpr::schema::VibrationalStencil::LANCZOS);
    gpr::io::NebDriverConfig driver;
    ASSERT_NO_THROW(gpr::io::applyDriverConfigFromCapnp(reader, driver));
    EXPECT_EQ(driver.vibrational_stencil, "lanczos");
}

}  // namespace
