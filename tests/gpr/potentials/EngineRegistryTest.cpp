// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The name-to-engine table: which library a --potential selects, where it is
// looked for, and the params message each engine reads. The engines are not
// loaded here except the in-tree harmonic one, which stands in for every
// name through --potential-library.

#include <gtest/gtest.h>

#ifdef USE_CAPNP
#include <capnp/message.h>
#include <capnp/serialize.h>
#include <kj/array.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "gpr/potentials/EngineRegistry.h"
#include "rgpot/rpc/Potentials.capnp.h"

namespace {

std::string fakeLibrary()
{
    const char* path = std::getenv("GPR_FAKE_ENGINE_LIBRARY");
    return path != nullptr ? path : "";
}

template <typename Params>
typename Params::Reader read(const std::vector<unsigned char>& bytes,
                             kj::Array<capnp::word>& storage)
{
    // Under clang capnp::word can be neither copied nor moved, so a
    // std::vector of words cannot be resized.
    storage = kj::heapArray<capnp::word>(bytes.size() / sizeof(capnp::word));
    std::memcpy(storage.begin(), bytes.data(), bytes.size());
    static thread_local std::unique_ptr<capnp::FlatArrayMessageReader> reader;
    reader = std::make_unique<capnp::FlatArrayMessageReader>(storage.asPtr());
    return reader->getRoot<Params>();
}

pot::EngineRequest uma()
{
    pot::EngineRequest request;
    request.potential = "uma";
    request.model_path = "/models/16_oxirane.pt2";
    request.device = "cpu";
    request.task_name = "omol";
    request.charge = -1;
    request.spin = 2;
    return request;
}

}  // namespace

TEST(EngineRegistry, UmaAndOmolShareTheUmaEngineAndParams)
{
    for (const char* name: {"uma", "omol"}) {
        auto request = uma();
        request.potential = name;
        pot::EngineBinding binding;
        std::string err;
        ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
        EXPECT_EQ(binding.library, "libuma_engine.so");
        EXPECT_EQ(binding.params_arm, "UmaParams");
        kj::Array<capnp::word> storage;
        auto params = read<::UmaParams>(binding.config, storage);
        EXPECT_EQ(std::string(params.getModelPath().cStr()),
                  "/models/16_oxirane.pt2");
        EXPECT_EQ(std::string(params.getTaskName().cStr()), "omol");
        EXPECT_EQ(std::string(params.getDevice().cStr()), "cpu");
        EXPECT_EQ(params.getCharge(), -1);
        EXPECT_EQ(params.getSpin(), 2);
    }
}

TEST(EngineRegistry, EngineDirAndOverrideSelectTheLibraryPath)
{
    auto request = uma();
    pot::EngineBinding binding;
    std::string err;
    request.engine_dir = "/opt/engines/";
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_EQ(binding.library, "/opt/engines/libuma_engine.so");
    request.engine_dir = "/opt/engines";
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_EQ(binding.library, "/opt/engines/libuma_engine.so");
    request.library = "/elsewhere/libcustom.so";
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_EQ(binding.library, "/elsewhere/libcustom.so");
}

TEST(EngineRegistry, MetatomicAndBuiltinArmsCarryTheirParams)
{
    pot::EngineRequest request;
    request.potential = "metatomic";
    request.model_path = "/models/pet-mad.pt";
    request.device = "cuda:0";
    pot::EngineBinding binding;
    std::string err;
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_EQ(binding.library, "libmetatomic_engine.so");
    kj::Array<capnp::word> storage;
    auto mta = read<::MetatomicParams>(binding.config, storage);
    EXPECT_EQ(std::string(mta.getModelPath().cStr()), "/models/pet-mad.pt");
    EXPECT_EQ(std::string(mta.getDevice().cStr()), "cuda:0");

    request = {};
    request.potential = "gfnff";
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_EQ(binding.library, "libxtb_engine.so");
    kj::Array<capnp::word> storage2;
    auto builtin = read<::BuiltinParams>(binding.config, storage2);
    EXPECT_EQ(std::string(builtin.getName().cStr()), "gfnff");
}

TEST(EngineRegistry, NamesWithoutAShippedEngineNeedAnExplicitLibrary)
{
    pot::EngineRequest request;
    request.potential = "lj";
    pot::EngineBinding binding;
    std::string err;
    EXPECT_FALSE(pot::resolveEngine(request, binding, err));
    EXPECT_NE(err.find("--potential-library"), std::string::npos) << err;
    request.library = "/engines/liblj.so";
    EXPECT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_FALSE(pot::engineRegistryKnows("nonesuch"));
    request.potential = "nonesuch";
    EXPECT_FALSE(pot::resolveEngine(request, binding, err));
    EXPECT_NE(err.find("nonesuch"), std::string::npos) << err;
}

TEST(EngineRegistry, CpmdUsesTheStrasbourgDeck)
{
    pot::EngineRequest request;
    request.potential = "cpmd";
    pot::EngineBinding binding;
    std::string err;
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_EQ(binding.library, "libcpmd_engine.so");
    EXPECT_EQ(binding.params_arm, "CPMDParams");
    EXPECT_TRUE(pot::engineIsGeneric("cpmd"));
    kj::Array<capnp::word> storage;
    auto params = read<::CPMDParams>(binding.config, storage);
    EXPECT_EQ(std::string(params.getFunctional().cStr()), "BLYP");
    EXPECT_DOUBLE_EQ(params.getCutOffRy(), 70.0);
    ASSERT_EQ(params.getInputSections().size(), 3u);
    EXPECT_EQ(params.getInputSections()[2].getCpmd().getMaxIter(), 400);
    EXPECT_DOUBLE_EQ(
        params.getInputSections()[2].getCpmd().getConvergenceOrbitals(),
        1.0e-5);
    auto pp = params.getInputSections()[1].getAtoms().getPseudopotentials();
    ASSERT_EQ(pp.size(), 2u);
    EXPECT_EQ(std::string(pp[0].getElement().cStr()), "Si");
    EXPECT_EQ(pp[0].getLmax(), 2);
    EXPECT_EQ(pp[0].getLoc(), 2);
    EXPECT_TRUE(pp[0].getKleinmanBylander());
    EXPECT_EQ(std::string(pp[1].getElement().cStr()), "N");
    auto cell = params.getInputSections()[0].getSystem().getCell();
    ASSERT_EQ(cell.size(), 6u);
    EXPECT_DOUBLE_EQ(cell[0], 14.0);
    EXPECT_DOUBLE_EQ(cell[1], 14.0);
    EXPECT_DOUBLE_EQ(cell[2], 14.0);
    EXPECT_EQ(std::string(params.getEnginePath().cStr()), "libcpmdc.so");
    EXPECT_EQ(pp[1].getLmax(), 1);
    EXPECT_EQ(pp[1].getLoc(), 1);
}

#ifdef GPR_SCHEMA_HAS_CP2K_CONFIG
TEST(EngineRegistry, Cp2kUsesTheAmorphousReferenceDeck)
{
    pot::EngineRequest request;
    request.potential = "cp2k";
    pot::EngineBinding binding;
    std::string err;
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_EQ(binding.library, "libcp2k_engine.so");
    EXPECT_EQ(binding.params_arm, "CP2KParams");
    EXPECT_TRUE(pot::engineIsGeneric("cp2k"));
    kj::Array<capnp::word> storage;
    auto params = read<::CP2KParams>(binding.config, storage);
    EXPECT_EQ(params.getInputTemplate().size(), 0u);
    EXPECT_EQ(std::string(params.getFunctional().cStr()), "PBE");
    EXPECT_EQ(std::string(params.getBasisSet().cStr()), "DZVP-MOLOPT-SR-GTH");
    EXPECT_EQ(std::string(params.getPseudopotential().cStr()), "GTH-PBE");
    EXPECT_EQ(std::string(params.getBasisSetFile().cStr()), "BASIS_MOLOPT");
    EXPECT_EQ(std::string(params.getPotentialFile().cStr()), "GTH_POTENTIALS");
    EXPECT_DOUBLE_EQ(params.getCutoffRy(), 650.0);
    EXPECT_DOUBLE_EQ(params.getRelCutoffRy(), 70.0);
    EXPECT_TRUE(params.getUks());
    EXPECT_EQ(std::string(params.getPeriodic().cStr()), "XYZ");
    EXPECT_DOUBLE_EQ(params.getEpsScf(), 1.0e-9);
    EXPECT_EQ(params.getMaxScf(), 30);
    EXPECT_EQ(params.getOuterMaxScf(), 10);
    EXPECT_TRUE(params.getOt());
    EXPECT_EQ(std::string(params.getEnginePath().cStr()), "libcp2kc_rgpot.so");
}

TEST(EngineRegistry, Cp2kTakesTheScfCapAndCriterionFromTheRequest)
{
    pot::EngineRequest request;
    request.potential = "cp2k";
    request.cp2k_max_scf = 80;
    request.cp2k_eps_scf = 1.0e-7;
    pot::EngineBinding binding;
    std::string err;
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    kj::Array<capnp::word> storage;
    auto params = read<::CP2KParams>(binding.config, storage);
    EXPECT_EQ(params.getMaxScf(), 80);
    EXPECT_DOUBLE_EQ(params.getEpsScf(), 1.0e-7);
}

TEST(EngineRegistry, Cp2kPassesAPotentialConfigArmThrough)
{
    capnp::MallocMessageBuilder message;
    auto cp2k = message.initRoot<::PotentialConfig>().initCp2k();
    cp2k.setCutoffRy(300.0);
    cp2k.setRelCutoffRy(40.0);
    cp2k.setEnginePath("/opt/cp2k/libcp2kc_rgpot.so");
    const auto words = capnp::messageToFlatArray(message);
    const auto bytes = words.asBytes();
    pot::EngineRequest request;
    request.potential = "cp2k";
    request.potential_config.assign(bytes.begin(), bytes.end());
    pot::EngineBinding binding;
    std::string err;
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_EQ(binding.params_arm, "CP2KParams");
    kj::Array<capnp::word> storage;
    auto params = read<::CP2KParams>(binding.config, storage);
    EXPECT_DOUBLE_EQ(params.getCutoffRy(), 300.0);
    EXPECT_DOUBLE_EQ(params.getRelCutoffRy(), 40.0);
    EXPECT_FALSE(params.getUks());
    EXPECT_EQ(std::string(params.getEnginePath().cStr()),
              "/opt/cp2k/libcp2kc_rgpot.so");
}
#endif

TEST(EngineRegistry, LammpsReadsTheParametersFile)
{
    const auto path =
        std::filesystem::temp_directory_path() / "gpr-lammps-params.txt";
    {
        std::ofstream out(path);
        ASSERT_TRUE(out.good());
        out << "# lj dimer\n"
            << "units metal\n"
            << "pair_style lj/cut 10.0\n"
            << "pair_coeff 1 1 0.2 2.5\n"
            << "type 10\n"
            << "mass 20.180\n"
            << "boundary f f f\n"
            << "newton_pair on\n";
    }
    pot::EngineRequest request;
    request.potential = "lammps";
    pot::EngineBinding binding;
    std::string err;
    EXPECT_FALSE(pot::resolveEngine(request, binding, err));
    EXPECT_NE(err.find("--lammps-params"), std::string::npos) << err;
    request.lammps_params_path = path.string();
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_EQ(binding.library, "liblammps_engine.so");
    EXPECT_EQ(binding.params_arm, "LammpsParams");
    EXPECT_TRUE(pot::engineIsGeneric("lammps"));
    kj::Array<capnp::word> storage;
    auto params = read<::LammpsParams>(binding.config, storage);
    EXPECT_EQ(std::string(params.getUnitsStyle().cStr()), "metal");
    EXPECT_EQ(std::string(params.getPairStyle().cStr()), "lj/cut 10.0");
    ASSERT_EQ(params.getPairCoeffs().size(), 1u);
    EXPECT_EQ(std::string(params.getPairCoeffs()[0].cStr()), "1 1 0.2 2.5");
    ASSERT_EQ(params.getTypeToAtomicNumber().size(), 1u);
    EXPECT_EQ(params.getTypeToAtomicNumber()[0], 10);
    ASSERT_EQ(params.getMasses().size(), 1u);
    EXPECT_DOUBLE_EQ(params.getMasses()[0], 20.180);
    EXPECT_EQ(std::string(params.getBoundary().cStr()), "f f f");
    EXPECT_TRUE(params.getNewtonPair());
    std::filesystem::remove(path);
}

TEST(EngineRegistry, LammpsRejectsAnUnknownKey)
{
    const auto path =
        std::filesystem::temp_directory_path() / "gpr-lammps-bad.txt";
    {
        std::ofstream out(path);
        out << "pair_style lj/cut 10.0\nextra pair_modify mix geometric\n";
    }
    pot::EngineRequest request;
    request.potential = "lammps";
    request.lammps_params_path = path.string();
    pot::EngineBinding binding;
    std::string err;
    EXPECT_FALSE(pot::resolveEngine(request, binding, err));
    EXPECT_NE(err.find("extra"), std::string::npos) << err;
    std::filesystem::remove(path);
}

TEST(EngineRegistry, CpmdTakesTheScfCapAndCriterionFromTheRequest)
{
    pot::EngineRequest request;
    request.potential = "cpmd";
    request.cpmd_scf_max_iter = 250;
    request.cpmd_scf_convergence = 1.0e-4;
    pot::EngineBinding binding;
    std::string err;
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    kj::Array<capnp::word> storage;
    auto params = read<::CPMDParams>(binding.config, storage);
    const auto cpmd = params.getInputSections()[2].getCpmd();
    EXPECT_EQ(cpmd.getMaxIter(), 250);
    EXPECT_DOUBLE_EQ(cpmd.getConvergenceOrbitals(), 1.0e-4);
}

TEST(EngineRegistry, ModelsAreRequiredWhereTheEngineLoadsOne)
{
    pot::EngineRequest request;
    request.potential = "uma";
    pot::EngineBinding binding;
    std::string err;
    EXPECT_FALSE(pot::resolveEngine(request, binding, err));
    EXPECT_NE(err.find("--model"), std::string::npos) << err;
}

TEST(EngineRegistry, EveryNameOpensThroughAnExplicitLibrary)
{
    ASSERT_FALSE(fakeLibrary().empty()) << "set GPR_FAKE_ENGINE_LIBRARY";
    for (const char* name: {"uma", "omol", "metatomic", "cpmd", "cp2k", "xtb",
                            "gfn2", "gfnff", "lj", "cuh2", "mopac"}) {
#ifndef GPR_SCHEMA_HAS_CP2K_CONFIG
        if (std::strcmp(name, "cp2k") == 0) continue;
#endif
        auto request = uma();
        request.potential = name;
        request.library = fakeLibrary();
        std::string err;
        pot::EngineBinding binding;
        auto engine = pot::openEngine(request, err, &binding);
        ASSERT_NE(engine, nullptr) << name << ": " << err;
        EXPECT_EQ(binding.library, fakeLibrary());
        const double x[3] = {2, 0, 0};
        const int z[1] = {1};
        const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
        double f[3], e;
        ASSERT_EQ(engine->force(1, x, z, box, f, &e, nullptr), 0);
        EXPECT_DOUBLE_EQ(e, 2.0);
    }
}

TEST(EngineRegistry, NonTorchEnginesDoNotRequireTorchForCudaDevices)
{
    ASSERT_FALSE(fakeLibrary().empty()) << "set GPR_FAKE_ENGINE_LIBRARY";
    for (const char* name:
         {"cpmd", "cp2k", "xtb", "gfn2", "gfnff", "lj", "cuh2", "mopac"}) {
#ifndef GPR_SCHEMA_HAS_CP2K_CONFIG
        if (std::strcmp(name, "cp2k") == 0) continue;
#endif
        auto request = uma();
        request.potential = name;
        request.library = fakeLibrary();
        request.device = "cuda:0";
        std::string err;
        auto engine = pot::openEngine(request, err);
        ASSERT_NE(engine, nullptr) << name << ": " << err;
        const double x[3] = {2, 0, 0};
        const int z[1] = {1};
        const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
        double f[3], e;
        ASSERT_EQ(engine->force(1, x, z, box, f, &e, nullptr), 0);
        EXPECT_DOUBLE_EQ(e, 2.0);
    }
}

TEST(EngineRegistry, ReportNamesLibraryAbiAndModelDigest)
{
    ASSERT_FALSE(fakeLibrary().empty()) << "set GPR_FAKE_ENGINE_LIBRARY";
    const std::string model = ::testing::TempDir() + "/engine_report_model.pt2";
    {
        std::FILE* f = std::fopen(model.c_str(), "wb");
        ASSERT_NE(f, nullptr);
        std::fwrite("abc", 1, 3, f);
        std::fclose(f);
    }
    auto request = uma();
    request.model_path = model;
    request.library = fakeLibrary();
    std::string err;
    pot::EngineBinding binding;
    auto engine = pot::openEngine(request, err, &binding);
    ASSERT_NE(engine, nullptr) << err;
    const auto report = pot::reportEngine(*engine, binding);
    EXPECT_EQ(report.abi_version, 1);
    EXPECT_EQ(report.params_arm, "UmaParams");
    EXPECT_EQ(report.model_path, model);
    EXPECT_EQ(
        report.model_sha256,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    EXPECT_NE(report.resolved_path.find("fake_engine"), std::string::npos)
        << report.resolved_path;
    const std::string line = pot::formatEngineReport(report);
    EXPECT_NE(line.find("abi=1"), std::string::npos) << line;
    EXPECT_NE(line.find("arm=UmaParams"), std::string::npos) << line;
    EXPECT_NE(line.find("sha256=ba7816bf"), std::string::npos) << line;
    // No tracking run is active in the test, so nothing records it.
    EXPECT_FALSE(pot::recordEngineProvenance(report));
}

TEST(EngineRegistry, ReportFlagsAnUnreadableModelAndSkipsEnginesWithoutOne)
{
    pot::EngineReport report;
    report.resolved_path = "/engines/libuma_engine.so";
    report.abi_version = 1;
    report.params_arm = "UmaParams";
    report.model_path = "/models/missing.pt2";
    EXPECT_NE(pot::formatEngineReport(report).find("sha256=unreadable"),
              std::string::npos);
    report.model_path.clear();
    EXPECT_EQ(pot::formatEngineReport(report).find("model="),
              std::string::npos);
}

namespace {

// A scratch install tree holding the in-tree engine under a table name.
struct ScratchTree {
    std::filesystem::path root;
    explicit ScratchTree(const std::string& name)
        : root(std::filesystem::path(::testing::TempDir()) / name)
    {
        std::filesystem::remove_all(root);
        std::filesystem::create_directories(root);
    }
    ~ScratchTree()
    {
        std::filesystem::remove_all(root);
    }
    std::string install(const std::filesystem::path& relative_dir) const
    {
        const auto dir = root / relative_dir;
        std::filesystem::create_directories(dir);
        std::filesystem::copy_file(
            fakeLibrary(), dir / "libuma_engine.so",
            std::filesystem::copy_options::overwrite_existing);
        return dir.string();
    }
};

struct EnvGuard {
    std::string name, saved;
    bool had;
    explicit EnvGuard(const char* n) : name(n)
    {
        const char* v = std::getenv(n);
        had = v != nullptr;
        if (had) saved = v;
        unsetenv(n);
    }
    ~EnvGuard()
    {
        if (had)
            setenv(name.c_str(), saved.c_str(), 1);
        else
            unsetenv(name.c_str());
    }
};

}  // namespace

TEST(OraclePath, DefaultIsTheEngineWhereOneLoadsThroughTheGenericTable)
{
    for (const char* name: {"uma", "omol"}) {
        const auto choice = pot::selectOraclePath("", name);
        EXPECT_TRUE(choice.engine) << name;
        EXPECT_TRUE(pot::selectOraclePath("auto", name).engine);
    }
    for (const char* name: {"metatomic", "xtb", "gfn2", "gfnff", "lj", "cuh2",
                            "mopac", "nwchem"}) {
        const auto choice = pot::selectOraclePath("", name);
        EXPECT_FALSE(choice.engine) << name;
        EXPECT_NE(choice.reason.find("no generic engine"), std::string::npos)
            << choice.reason;
    }
}

TEST(OraclePath, ExplicitChoicesAreHonouredForEveryName)
{
    EXPECT_FALSE(pot::selectOraclePath("direct", "uma").engine);
    EXPECT_TRUE(pot::selectOraclePath("engine", "lj").engine);
    const auto line =
        pot::formatOraclePath(pot::selectOraclePath("direct", "uma"), "uma");
    EXPECT_NE(line.find("[startup] oracle path=direct"), std::string::npos)
        << line;
    EXPECT_NE(line.find("--oracle-path direct"), std::string::npos) << line;
    EXPECT_NE(
        pot::formatOraclePath(pot::selectOraclePath("", "uma"), "uma")
            .find(
                "[startup] oracle path=engine potential=uma reason=\"default"),
        std::string::npos);
}

TEST(EngineSearch, FindsTheLibraryWithoutAFlagInEachDefaultPlace)
{
    ASSERT_FALSE(fakeLibrary().empty()) << "set GPR_FAKE_ENGINE_LIBRARY";
    EnvGuard guard("RGPOT_ENGINE_PATH");
    struct Case {
        const char* name;
        const char* relative;
        bool via_env;
    };
    // prefix/bin is the executable's directory; the install prefix is above it.
    const Case cases[] = {
        {"install_lib", "prefix/lib", false},
        {"install_lib64", "prefix/lib64", false},
        {"beside_exe", "prefix/bin", false},
        {"build_tree", "prefix/bin/subprojects/rgpot/CppCore/rgpot/UmaPot",
         false},
        {"env_path", "elsewhere", true},
    };
    for (const Case& c: cases) {
        SCOPED_TRACE(c.name);
        ScratchTree tree(std::string("engine_search_") + c.name);
        const std::string where = tree.install(c.relative);
        std::filesystem::create_directories(tree.root / "prefix" / "bin");
        auto request = uma();
        request.executable_dir = (tree.root / "prefix" / "bin").string();
        if (c.via_env) setenv("RGPOT_ENGINE_PATH", where.c_str(), 1);
        pot::EngineBinding binding;
        std::string err;
        auto engine = pot::openEngine(request, err, &binding);
        ASSERT_NE(engine, nullptr) << err;
        EXPECT_EQ(std::filesystem::path(binding.library).parent_path(),
                  std::filesystem::path(where).lexically_normal());
        EXPECT_FALSE(binding.searched.empty());
        unsetenv("RGPOT_ENGINE_PATH");
    }
}

TEST(EngineSearch, AnExplicitDirectoryIsAuthoritativeAndNamedWhenEmpty)
{
    EnvGuard guard("RGPOT_ENGINE_PATH");
    ScratchTree tree("engine_search_explicit");
    tree.install("prefix/lib");
    auto request = uma();
    request.engine_dir = (tree.root / "empty").string();
    request.executable_dir = (tree.root / "prefix" / "bin").string();
    std::string err;
    EXPECT_EQ(pot::openEngine(request, err), nullptr);
    EXPECT_NE(err.find((tree.root / "empty" / "libuma_engine.so").string()),
              std::string::npos)
        << err;
}

TEST(EngineSearch, FlagsOutrankTheEnvironmentAndTheDefaults)
{
    ASSERT_FALSE(fakeLibrary().empty()) << "set GPR_FAKE_ENGINE_LIBRARY";
    EnvGuard guard("RGPOT_ENGINE_PATH");
    ScratchTree tree("engine_search_priority");
    const std::string flag_dir = tree.install("flag");
    const std::string env_dir = tree.install("env");
    tree.install("prefix/lib");
    setenv("RGPOT_ENGINE_PATH", env_dir.c_str(), 1);
    auto request = uma();
    request.executable_dir = (tree.root / "prefix" / "bin").string();
    pot::EngineBinding binding;
    std::string err;
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_EQ(std::filesystem::path(binding.library).parent_path(),
              std::filesystem::path(env_dir));
    request.engine_dir = flag_dir;
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_EQ(std::filesystem::path(binding.library).parent_path(),
              std::filesystem::path(flag_dir));
}

TEST(EngineSearch, MissingLibraryNamesEveryPlaceSearchedAndDoesNotFallBack)
{
    EnvGuard guard("RGPOT_ENGINE_PATH");
    ScratchTree tree("engine_search_missing");
    std::filesystem::create_directories(tree.root / "prefix" / "bin");
    setenv("RGPOT_ENGINE_PATH", "/nonexistent/a:/nonexistent/b", 1);
    auto request = uma();
    request.potential = "metatomic";
    request.executable_dir = (tree.root / "prefix" / "bin").string();
    std::string err;
    auto engine = pot::openEngine(request, err);
    EXPECT_EQ(engine, nullptr);
    for (const std::string& place:
         {std::string("/nonexistent/a"), std::string("/nonexistent/b"),
          (tree.root / "prefix" / "lib").string(),
          (tree.root / "prefix" / "lib64").string(),
          (tree.root / "prefix" / "bin").string(),
          (tree.root / "prefix" / "bin" / "subprojects" / "rgpot" / "CppCore" /
           "rgpot" / "MetatomicPot")
              .string(),
          std::string("loader's search path")}) {
        EXPECT_NE(err.find(place), std::string::npos)
            << "'" << place << "' missing from: " << err;
    }
    EXPECT_NE(err.find("libmetatomic_engine.so"), std::string::npos) << err;
}
#endif  // USE_CAPNP
