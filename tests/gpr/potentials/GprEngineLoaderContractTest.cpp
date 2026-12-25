// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/// libgpr_engine.so against the contracts its hosts' loaders actually apply.
///
/// eOn selects a backend by which library it dlopens
/// (client/potentials/Rgpot/GenericEngineLoader.cpp), and it resolves a
/// fixed four-symbol set, compares rgpot_engine_abi_version() against
/// its own RGPOT_ENGINE_ABI_VERSION, then calls create. Anything less
/// and it throws "engine C ABI missing/mismatch" before a single force
/// is asked for. rgpot's own loader (EnginePotential::load in rgpot-core)
/// also reads a fifth symbol, rgpot_engine_abi_stamp, and accepts the
/// same major and layout revision when the plugin minor is at most its
/// own RGPOT_ENGINE_ABI_MINOR. A library without the symbol is served as
/// {1, 0, 1} without the later optional symbols. A newer minor (for
/// example "engine ABI stamp 1.12 (layout 1) cannot serve host stamp 1.11
/// (layout 1)") or a different major or layout is refused. The plugin's
/// own rgpot_engine_abi_compatible answers that same rule: equal major,
/// equal layout revision, and a plugin minor no newer than the host's.
/// An older plugin minor is accepted and a newer one is refused. This
/// test still requires the loaded stamp to equal the header macros.
///
/// Those contracts live in other repositories, so nothing here fails when
/// they break. These pin them from this side: a change that drops a symbol,
/// renames one, or moves the ABI version or stamp breaks this test rather
/// than breaking a host silently at load time.

#include <dlfcn.h>
#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "gpr/capi/gpridge_c.h"
#include "gpr/potentials/EnginePotential.h"
#include "gpr/potentials/gpr_engine_curvature.h"
#include "gpr/potentials/rgpot_engine_c_abi.h"

namespace {

/// Where the built engine is. The test skips rather than passes when it
/// is absent, since a vacuous pass here would be worse than no test.
std::string enginePath()
{
    const char* env = std::getenv("GPR_ENGINE_LIBRARY");
    return env != nullptr ? std::string(env) : std::string();
}

void ljEnergyGradient(const double* x, double& energy,
                      std::vector<double>& gradient)
{
    double bond[3] = {0.0, 0.0, 0.0};
    double d2 = 0.0;
    for (int a = 0; a < 3; ++a) {
        bond[a] = x[3 + a] - x[a];
        d2 += bond[a] * bond[a];
    }
    const double d = std::sqrt(d2);
    const double inv = 1.0 / d;
    const double inv2 = inv * inv;
    const double inv6 = inv2 * inv2 * inv2;
    const double inv12 = inv6 * inv6;
    energy = 4.0 * (inv12 - inv6);
    const double slope = 24.0 * inv * (inv6 - 2.0 * inv12);
    gradient.assign(6, 0.0);
    for (int a = 0; a < 3; ++a) {
        const double comp = slope * bond[a] * inv;
        gradient[3 + a] = comp;
        gradient[a] = -comp;
    }
}

std::vector<unsigned char> buildResidualConfig(long n_atoms,
                                               const std::vector<double>& x_ts,
                                               double e_ts,
                                               const std::vector<double>& h_ts,
                                               int hill_policy)
{
    const gpr_model_config_t defaults = gpr_model_config_defaults();
    RgpotEngineGprResidualPrior hdr{};
    hdr.magic = RGPOT_ENGINE_GPR_RESIDUAL_PRIOR_MAGIC;
    hdr.version = RGPOT_ENGINE_GPR_RESIDUAL_PRIOR_VERSION;
    hdr.n_atoms = n_atoms;
    hdr.hill_policy = hill_policy;
    hdr.has_gradient = 0;
    hdr.reference_energy = e_ts;
    hdr.sigma2 = defaults.sigma2;
    hdr.jitter_sigma2 = defaults.jitter_sigma2;
    hdr.magn_sigma2 = defaults.magn_sigma2;
    hdr.const_sigma2 = defaults.const_sigma2;
    hdr.prior_mu = defaults.prior_mu;
    hdr.prior_nu = defaults.prior_nu;
    hdr.prior_s2 = defaults.prior_s2;
    hdr.optim_alg = defaults.optim_alg;
    hdr.max_iter = defaults.max_iter;
    hdr.tol_func = defaults.tol_func;
    hdr.tol_sol = defaults.tol_sol;
    hdr.report_level = defaults.report_level;
    hdr.tp_hyperprior_a = defaults.tp_hyperprior_a;
    hdr.tp_hyperprior_b = defaults.tp_hyperprior_b;
    hdr.use_zbl_prior_mean = defaults.use_zbl_prior_mean;
    hdr.use_ff_prior_mean = defaults.use_ff_prior_mean;

    std::vector<unsigned char> buf(sizeof(hdr) + (x_ts.size() + h_ts.size()) *
                                                     sizeof(double));
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    std::memcpy(buf.data() + sizeof(hdr), x_ts.data(),
                x_ts.size() * sizeof(double));
    std::memcpy(buf.data() + sizeof(hdr) + x_ts.size() * sizeof(double),
                h_ts.data(), h_ts.size() * sizeof(double));
    return buf;
}

class GprEngineLoaderContract : public ::testing::Test {
protected:
    static void SetUpTestSuite()
    {
        const std::string path = enginePath();
        if (path.empty()) {
            return;
        }
        // RTLD_NOW | RTLD_GLOBAL is what GenericEngineLoader passes, and
        // RTLD_NOW is the part that matters: an unresolved symbol shows
        // up here rather than at the first call.
        suite_handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
        ASSERT_NE(suite_handle_, nullptr) << dlerror();
    }

    static void TearDownTestSuite()
    {
        // Keep the engine handle until process exit. The production
        // integration keeps the backend loaded for the process lifetime,
        // and unloading sanitizer-instrumented dependencies here leaves
        // loader-side bookkeeping that LeakSanitizer reports.
        suite_handle_ = nullptr;
    }

    void SetUp() override
    {
        if (enginePath().empty()) {
            GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built "
                            "libgpr_engine.so";
        }
        ASSERT_NE(suite_handle_, nullptr) << "engine handle was not opened";
    }

    static void* suite_handle_;
};

void* GprEngineLoaderContract::suite_handle_ = nullptr;

// A process that does not already map libreadcon_core.so loads it as a
// dependency of libgpr_engine.so. initial-exec TLS survives one dlopen
// from the surplus and fails the next with "cannot allocate memory in
// static TLS block". eOn opens the engine that way, and that is how UMA
// is loaded.
TEST(GprEngineLoaderDlopen, SucceedsTwiceWithReadcon)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    const pid_t child = fork();
    ASSERT_NE(child, -1) << "fork failed";
    if (child == 0) {
        dlerror();
        void* first = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (first == nullptr) _exit(11);
        dlclose(first);
        dlerror();
        void* second = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (second == nullptr) _exit(12);
        dlclose(second);
        _exit(0);
    }
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status)) << "child did not exit normally";
    EXPECT_EQ(WEXITSTATUS(status), 0) << "second dlopen failed";
}

TEST_F(GprEngineLoaderContract, ExportsTheSymbolsEonResolves)
{
    // Exactly the four GenericEngineLoader looks up, in its order.
    for (const char* name: {"rgpot_engine_abi_version", "rgpot_engine_create",
                            "rgpot_engine_destroy", "rgpot_engine_force"}) {
        dlerror();
        void* sym = dlsym(suite_handle_, name);
        EXPECT_NE(sym, nullptr) << name
                                << " is missing; eOn throws \"engine C ABI "
                                   "missing/mismatch\" on this: "
                                << dlerror();
    }
    for (const char* opt:
         {"rgpot_engine_hessian_checked", "rgpot_engine_hessian_action_checked",
          "rgpot_engine_prediction_supported_checked",
          "rgpot_engine_predict_variance_checked", "rgpot_engine_gpr_stats",
          "rgpot_engine_last_error"}) {
        dlerror();
        void* sym = dlsym(suite_handle_, opt);
        EXPECT_NE(sym, nullptr) << opt << " missing: " << dlerror();
    }
}

TEST_F(GprEngineLoaderContract, ReportsTheAbiVersionEonCompilesAgainst)
{
    auto abi = reinterpret_cast<int (*)()>(
        dlsym(suite_handle_, "rgpot_engine_abi_version"));
    ASSERT_NE(abi, nullptr);
    EXPECT_EQ(abi(), RGPOT_ENGINE_ABI_VERSION)
        << "eOn compares this against its own copy of the header and "
           "refuses the library on a mismatch";
}

TEST_F(GprEngineLoaderContract, ReportsTheAbiStampOfThePinnedHeader)
{
    using stamp_fn = RgpotEngineAbiStamp (*)();
    auto stamp_of = reinterpret_cast<stamp_fn>(
        dlsym(suite_handle_, "rgpot_engine_abi_stamp"));
    ASSERT_NE(stamp_of, nullptr)
        << "rgpot's loader serves a library without rgpot_engine_abi_stamp "
           "as {1, 0, 1} without the later optional symbols; a newer minor "
           "(for example \"engine ABI stamp 1.12 (layout 1) cannot serve "
           "host stamp 1.11 (layout 1)\") or a different major or layout "
           "is refused";
    const RgpotEngineAbiStamp stamp = stamp_of();
    EXPECT_EQ(stamp.abi_major, RGPOT_ENGINE_ABI_VERSION);
    EXPECT_EQ(stamp.abi_minor, RGPOT_ENGINE_ABI_MINOR);
    EXPECT_EQ(stamp.layout_revision, RGPOT_ENGINE_ABI_LAYOUT_REVISION);
}

// rgpot_engine_abi_compatible is this plugin answering a host stamp.
// The published rule, RgpotEngineAbiStamp::serves in the vendored
// rgpot-core, is equal major, equal layout revision, and a plugin minor
// no newer than the host. These four stamps pin both minor directions
// and both mismatches. The loaded library is this plugin, so a higher
// host minor means the plugin is the older one.
TEST_F(GprEngineLoaderContract, ServesOlderPluginMinorAndRefusesNewerOrMismatch)
{
    using compat_fn = int (*)(const RgpotEngineAbiStamp*);
    auto compat_sym = reinterpret_cast<compat_fn>(
        dlsym(suite_handle_, "rgpot_engine_abi_compatible"));
    ASSERT_NE(compat_sym, nullptr);
    static_assert(RGPOT_ENGINE_ABI_MINOR > 0,
                  "one minor behind the plugin must not wrap");

    const RgpotEngineAbiStamp older_plugin{
        RGPOT_ENGINE_ABI_VERSION,
        static_cast<unsigned short>(RGPOT_ENGINE_ABI_MINOR + 1),
        RGPOT_ENGINE_ABI_LAYOUT_REVISION};
    EXPECT_EQ(compat_sym(&older_plugin), 1);

    const RgpotEngineAbiStamp newer_plugin{RGPOT_ENGINE_ABI_VERSION, 0,
                                           RGPOT_ENGINE_ABI_LAYOUT_REVISION};
    EXPECT_EQ(compat_sym(&newer_plugin), 0);
    const RgpotEngineAbiStamp one_behind{
        RGPOT_ENGINE_ABI_VERSION,
        static_cast<unsigned short>(RGPOT_ENGINE_ABI_MINOR - 1),
        RGPOT_ENGINE_ABI_LAYOUT_REVISION};
    EXPECT_EQ(compat_sym(&one_behind), 0);

    const RgpotEngineAbiStamp wrong_major{
        static_cast<unsigned short>(RGPOT_ENGINE_ABI_VERSION + 1),
        RGPOT_ENGINE_ABI_MINOR, RGPOT_ENGINE_ABI_LAYOUT_REVISION};
    EXPECT_EQ(compat_sym(&wrong_major), 0);
    const RgpotEngineAbiStamp wrong_layout{
        RGPOT_ENGINE_ABI_VERSION, RGPOT_ENGINE_ABI_MINOR,
        static_cast<unsigned short>(RGPOT_ENGINE_ABI_LAYOUT_REVISION + 1)};
    EXPECT_EQ(compat_sym(&wrong_layout), 0);
}

TEST_F(GprEngineLoaderContract, ExportsGenericEngineAbiStampAndCompatibility)
{
    using stamp_fn = RgpotEngineAbiStamp (*)();
    using compat_fn = int (*)(const RgpotEngineAbiStamp*);
    auto stamp_sym = reinterpret_cast<stamp_fn>(
        dlsym(suite_handle_, "rgpot_engine_abi_stamp"));
    auto compat_sym = reinterpret_cast<compat_fn>(
        dlsym(suite_handle_, "rgpot_engine_abi_compatible"));
    ASSERT_NE(stamp_sym, nullptr);
    ASSERT_NE(compat_sym, nullptr);

    const RgpotEngineAbiStamp stamp = stamp_sym();
    EXPECT_EQ(stamp.abi_major, RGPOT_ENGINE_ABI_VERSION);
    EXPECT_EQ(stamp.abi_minor, RGPOT_ENGINE_ABI_MINOR);
    EXPECT_EQ(stamp.layout_revision, RGPOT_ENGINE_ABI_LAYOUT_REVISION);

    EXPECT_EQ(compat_sym(nullptr), 0);
    EXPECT_EQ(compat_sym(&stamp), 1);
    // Host minor above this plugin: the plugin is the older minor.
    const RgpotEngineAbiStamp newer_host{
        RGPOT_ENGINE_ABI_VERSION,
        static_cast<unsigned short>(RGPOT_ENGINE_ABI_MINOR + 1),
        RGPOT_ENGINE_ABI_LAYOUT_REVISION};
    EXPECT_EQ(compat_sym(&newer_host), 1);
    // Host minor below this plugin: the plugin is the newer minor.
    // Minor 0 is the stamp of a library without rgpot_engine_abi_stamp.
    const RgpotEngineAbiStamp older_host{RGPOT_ENGINE_ABI_VERSION, 0,
                                         RGPOT_ENGINE_ABI_LAYOUT_REVISION};
    EXPECT_EQ(compat_sym(&older_host), 0);
    const RgpotEngineAbiStamp wrong_major{
        static_cast<unsigned short>(RGPOT_ENGINE_ABI_VERSION + 1),
        RGPOT_ENGINE_ABI_MINOR, RGPOT_ENGINE_ABI_LAYOUT_REVISION};
    EXPECT_EQ(compat_sym(&wrong_major), 0);
    const RgpotEngineAbiStamp wrong_layout{
        RGPOT_ENGINE_ABI_VERSION, RGPOT_ENGINE_ABI_MINOR,
        static_cast<unsigned short>(RGPOT_ENGINE_ABI_LAYOUT_REVISION + 1)};
    EXPECT_EQ(compat_sym(&wrong_layout), 0);

    using caps_fn = int (*)(const RgpotEnginePot*, RgpotEngineCaps*);
    using name_fn = const char* (*)();
    using version_fn = const char* (*)();
    using digest_fn =
        std::size_t (*)(const RgpotEnginePot*, char*, std::size_t);
    using threads_fn = int (*)(RgpotEnginePot*, int, int);
    using charge_spin_fn = int (*)(RgpotEnginePot*, int, int);
    using select_orbitals_fn = int (*)(RgpotEnginePot*, long long);
    using copy_orbitals_fn = int (*)(RgpotEnginePot*, long long, long long);
    using neighbor_options_fn =
        long (*)(const RgpotEnginePot*, RgpotEngineNeighborOptions*, long);
    using hvp_fn = int (*)(RgpotEnginePot*, long, const double*, const int*,
                           const double*, double*, const double*);
    using last_error_fn =
        std::size_t (*)(const RgpotEnginePot*, char*, std::size_t);
    using create_fn =
        RgpotEnginePot* (*)(const void*, std::size_t, char*, std::size_t);
    using destroy_fn = void (*)(RgpotEnginePot*);

    auto caps_sym =
        reinterpret_cast<caps_fn>(dlsym(suite_handle_, "rgpot_engine_caps"));
    auto name_sym =
        reinterpret_cast<name_fn>(dlsym(suite_handle_, "rgpot_engine_name"));
    auto version_sym = reinterpret_cast<version_fn>(
        dlsym(suite_handle_, "rgpot_engine_version"));
    auto digest_sym = reinterpret_cast<digest_fn>(
        dlsym(suite_handle_, "rgpot_engine_model_digest"));
    auto threads_sym = reinterpret_cast<threads_fn>(
        dlsym(suite_handle_, "rgpot_engine_set_num_threads"));
    auto charge_spin_sym = reinterpret_cast<charge_spin_fn>(
        dlsym(suite_handle_, "rgpot_engine_set_charge_spin"));
    auto select_orbitals_sym = reinterpret_cast<select_orbitals_fn>(
        dlsym(suite_handle_, "rgpot_engine_select_orbitals"));
    auto copy_orbitals_sym = reinterpret_cast<copy_orbitals_fn>(
        dlsym(suite_handle_, "rgpot_engine_copy_orbitals"));
    auto neighbor_options_sym = reinterpret_cast<neighbor_options_fn>(
        dlsym(suite_handle_, "rgpot_engine_neighbor_options"));
    auto hvp_sym =
        reinterpret_cast<hvp_fn>(dlsym(suite_handle_, "rgpot_engine_hvp"));
    auto last_error_sym = reinterpret_cast<last_error_fn>(
        dlsym(suite_handle_, "rgpot_engine_last_error"));
    auto create_sym = reinterpret_cast<create_fn>(
        dlsym(suite_handle_, "rgpot_engine_create"));
    auto destroy_sym = reinterpret_cast<destroy_fn>(
        dlsym(suite_handle_, "rgpot_engine_destroy"));

    ASSERT_NE(caps_sym, nullptr);
    ASSERT_NE(name_sym, nullptr);
    ASSERT_NE(version_sym, nullptr);
    ASSERT_NE(digest_sym, nullptr);
    ASSERT_NE(threads_sym, nullptr);
    ASSERT_NE(charge_spin_sym, nullptr);
    ASSERT_NE(select_orbitals_sym, nullptr);
    ASSERT_NE(copy_orbitals_sym, nullptr);
    ASSERT_NE(neighbor_options_sym, nullptr);
    ASSERT_NE(hvp_sym, nullptr);
    ASSERT_NE(last_error_sym, nullptr);
    ASSERT_NE(create_sym, nullptr);
    ASSERT_NE(destroy_sym, nullptr);

    EXPECT_STREQ(name_sym(), "gpr");
    EXPECT_EQ(std::string(version_sym()).rfind("gpr/", 0), 0u);

    char err[256]{};
    RgpotEnginePot* pot = create_sym(nullptr, 0, err, sizeof err);
    ASSERT_NE(pot, nullptr) << err;

    RgpotEngineCaps caps{};
    caps.size = sizeof(RgpotEngineCaps);
    EXPECT_EQ(caps_sym(pot, &caps), 0);
    EXPECT_EQ(caps.size, sizeof(RgpotEngineCaps));
    EXPECT_EQ(caps.reentrancy, 1);
    EXPECT_EQ(caps.orbital_selection, 0);
    EXPECT_EQ(caps.orbital_copy, 0);
    EXPECT_EQ(caps.analytic_hvp, 0);

    char digest[65] = {'x'};
    EXPECT_EQ(digest_sym(pot, digest, sizeof digest), 0u);
    EXPECT_EQ(digest[0], '\0');

    EXPECT_EQ(threads_sym(pot, 0, 0), RGPOT_ENGINE_OK);
    EXPECT_EQ(threads_sym(pot, -1, 0), RGPOT_ENGINE_OK);
    EXPECT_EQ(threads_sym(pot, 1, 1), RGPOT_ENGINE_ERR_UNSUPPORTED);
    EXPECT_GT(last_error_sym(pot, err, sizeof err), 0u);
    EXPECT_EQ(charge_spin_sym(pot, 0, 0), RGPOT_ENGINE_ERR_INVALID);
    EXPECT_EQ(charge_spin_sym(pot, 0, 1), RGPOT_ENGINE_ERR_UNSUPPORTED);
    EXPECT_EQ(select_orbitals_sym(nullptr, 0), RGPOT_ENGINE_ERR_INVALID);
    EXPECT_EQ(select_orbitals_sym(pot, 0), RGPOT_ENGINE_ERR_UNSUPPORTED);
    EXPECT_GT(last_error_sym(pot, err, sizeof err), 0u);
    EXPECT_EQ(copy_orbitals_sym(nullptr, 0, 1), RGPOT_ENGINE_ERR_INVALID);
    EXPECT_EQ(copy_orbitals_sym(pot, 0, 1), RGPOT_ENGINE_ERR_UNSUPPORTED);
    EXPECT_GT(last_error_sym(pot, err, sizeof err), 0u);
    EXPECT_EQ(neighbor_options_sym(pot, nullptr, 0), 0);
    const double pos_hvp[3] = {0.0, 0.0, 0.0};
    const int z_hvp[1] = {1};
    const double dir_hvp[3] = {1.0, 0.0, 0.0};
    double hv_out[3] = {0.0, 0.0, 0.0};
    const double box_hvp[9] = {10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0};
    EXPECT_EQ(hvp_sym(pot, 1, pos_hvp, z_hvp, dir_hvp, hv_out, box_hvp),
              RGPOT_ENGINE_ERR_UNSUPPORTED);
    destroy_sym(pot);
}

TEST_F(GprEngineLoaderContract, CreatesWithTheEmptyConfigEonPassesByDefault)
{
    using create_fn =
        RgpotEnginePot* (*)(const void*, std::size_t, char*, std::size_t);
    using destroy_fn = void (*)(RgpotEnginePot*);
    auto create = reinterpret_cast<create_fn>(
        dlsym(suite_handle_, "rgpot_engine_create"));
    auto destroy = reinterpret_cast<destroy_fn>(
        dlsym(suite_handle_, "rgpot_engine_destroy"));
    ASSERT_NE(create, nullptr);
    ASSERT_NE(destroy, nullptr);

    // A host with no configured backend arm passes an empty blob, which
    // must succeed: eOn treats a null return as a hard failure and never
    // reaches set_callbacks, so a learning engine that refused an empty
    // config could not be loaded by eOn at all.
    char err[1024]{};
    RgpotEnginePot* pot = create(nullptr, 0, err, sizeof err);
    EXPECT_NE(pot, nullptr) << "create rejected an empty config: " << err;
    if (pot != nullptr) destroy(pot);
}

TEST_F(GprEngineLoaderContract, AcceptsTheInterimGateConfig)
{
    using create_fn =
        RgpotEnginePot* (*)(const void*, std::size_t, char*, std::size_t);
    using destroy_fn = void (*)(RgpotEnginePot*);
    auto create = reinterpret_cast<create_fn>(
        dlsym(suite_handle_, "rgpot_engine_create"));
    auto destroy = reinterpret_cast<destroy_fn>(
        dlsym(suite_handle_, "rgpot_engine_destroy"));
    ASSERT_NE(create, nullptr);
    ASSERT_NE(destroy, nullptr);

    RgpotEngineGprGate gate{};
    gate.magic = RGPOT_ENGINE_GPR_GATE_MAGIC;
    gate.version = RGPOT_ENGINE_GPR_GATE_VERSION;
    gate.sigmaLoFactor = 1.0;
    gate.sigmaHiFactor = 20.0;
    gate.certifyBelowForce = 0.05;
    gate.refitTrainingRevisions = 5;

    char err[1024]{};
    RgpotEnginePot* pot = create(&gate, sizeof gate, err, sizeof err);
    EXPECT_NE(pot, nullptr) << "gate config rejected: " << err;
    if (pot != nullptr) destroy(pot);
}

TEST_F(GprEngineLoaderContract, RejectsAConfigItCannotRead)
{
    using create_fn =
        RgpotEnginePot* (*)(const void*, std::size_t, char*, std::size_t);
    auto create = reinterpret_cast<create_fn>(
        dlsym(suite_handle_, "rgpot_engine_create"));
    ASSERT_NE(create, nullptr);

    // Silently ignoring an unreadable config is the failure mode that
    // hurts: the caller believes the gate is set, the engine runs with
    // the certificate off, and the driver's convergence goes unbacked.
    const char junk[16] = {0};
    char err[1024]{};
    EXPECT_EQ(create(junk, sizeof junk, err, sizeof err), nullptr)
        << "an unreadable config was accepted rather than reported";
    EXPECT_NE(std::string(err).find("gpr engine"), std::string::npos)
        << "failure did not name the engine: " << err;
}

TEST(GprEngineResidualPrior, CurvatureActionMatchesDenseHessianAndCountsOps)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    const std::size_t d = 6;
    const std::vector<double> x_ts = {0.0, 0.0, 0.0, 1.2, 0.02, 0.0};
    std::vector<double> h_ts(d * d, 0.0);
    for (std::size_t i = 0; i < d; ++i) {
        h_ts[i * d + i] = static_cast<double>(i + 1);
    }
    const std::vector<double> v = {0.3, -0.7, 0.2, 0.5, 1.1, -0.4};
    const auto cfg = buildResidualConfig(2, x_ts, 0.0, h_ts, RGPOT_GPR_HILL_GP);
    std::string err;
    auto engine = pot::EnginePotential::open(path, cfg, err);
    ASSERT_NE(engine, nullptr) << err;
    ASSERT_TRUE(engine->hasHessianChecked());
    ASSERT_TRUE(engine->hasHessianActionChecked());
    ASSERT_TRUE(engine->hasPredictionSupportedChecked());
    ASSERT_TRUE(engine->hasGprStats());

    const int z[2] = {1, 1};
    std::vector<double> hv(d, 0.0);
    unsigned long long ops = 0;
    double scale = 0.0;
    ASSERT_EQ(engine->hessianActionChecked(2, x_ts.data(), x_ts.size(), z,
                                           v.data(), v.size(), hv.data(),
                                           hv.size(), nullptr, &ops, &scale),
              RGPOT_ENGINE_OK);
    const double eps = std::numeric_limits<double>::epsilon();
    const double bar0 = static_cast<double>(ops) * eps * scale;
    for (std::size_t row = 0; row < d; ++row) {
        double expected = 0.0;
        for (std::size_t col = 0; col < d; ++col) {
            expected += h_ts[row * d + col] * v[col];
        }
        EXPECT_LE(std::abs(hv[row] - expected), bar0);
    }

    // Learn 4 LJ geometries via LEARN_POINTS hint, plus a duplicate to check
    // bitwise deduplication.
    std::vector<double> xs;
    std::vector<double> es;
    std::vector<double> gs;
    for (int i = 0; i < 4; ++i) {
        const double bond = 1.0 + 0.15 * static_cast<double>(i);
        const double lat = 0.05 * static_cast<double>(i);
        const std::vector<double> x = {0.0, 0.0, 0.0, bond, lat, 0.0};
        double e = 0.0;
        std::vector<double> g;
        ljEnergyGradient(x.data(), e, g);
        xs.insert(xs.end(), x.begin(), x.end());
        es.push_back(e);
        gs.insert(gs.end(), g.begin(), g.end());
        if (i == 1) {
            xs.insert(xs.end(), x.begin(), x.end());
            es.push_back(e);
            gs.insert(gs.end(), g.begin(), g.end());
        }
    }
    RgpotEngineGprHint hint{};
    hint.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
    hint.version = RGPOT_ENGINE_GPR_HINT_VERSION;
    hint.kind = RGPOT_ENGINE_GPR_HINT_LEARN_POINTS;
    hint.n_points = static_cast<long>(es.size());
    hint.n_coords = static_cast<long>(d);
    std::vector<unsigned char> msg(
        sizeof(hint) + (xs.size() + es.size() + gs.size()) * sizeof(double));
    std::memcpy(msg.data(), &hint, sizeof(hint));
    double* payload = reinterpret_cast<double*>(msg.data() + sizeof(hint));
    std::copy(xs.begin(), xs.end(), payload);
    std::copy(es.begin(), es.end(), payload + xs.size());
    std::copy(gs.begin(), gs.end(), payload + xs.size() + es.size());
    ASSERT_EQ(engine->hint(msg, err), RGPOT_ENGINE_OK) << err;

    EXPECT_EQ(engine->modelState(), 0u);
    testing::internal::CaptureStderr();
    ASSERT_EQ(engine->hessianActionChecked(2, x_ts.data(), x_ts.size(), z,
                                           v.data(), v.size(), hv.data(),
                                           hv.size(), nullptr, &ops, &scale),
              RGPOT_ENGINE_OK);
    const std::string hssvd_stderr = testing::internal::GetCapturedStderr();
    double hssvd_cond = 0.0;
    int hssvd_rank = 0;
    long long hssvd_nobs = 0;
    double hssvd_eig_kept_min = 0.0;
    double hssvd_eig_dropped_max = -1.0;
    const auto marker = hssvd_stderr.find("[hssvd] dual-kernel ");
    ASSERT_NE(marker, std::string::npos) << hssvd_stderr;
    ASSERT_EQ(std::sscanf(hssvd_stderr.c_str() + marker,
                          "[hssvd] dual-kernel rank=%d of nobs=%lld"
                          " cond(Psi)=%lf eig_kept_min=%le eig_dropped_max=%le",
                          &hssvd_rank, &hssvd_nobs, &hssvd_cond,
                          &hssvd_eig_kept_min, &hssvd_eig_dropped_max),
              5)
        << hssvd_stderr;
    EXPECT_GE(hssvd_cond, 1.0);
    EXPECT_EQ(hssvd_rank, 8);
    EXPECT_EQ(hssvd_nobs, 28);
    // Golden from scripts/verify_goldens.py (numpy=1.26.4, scipy=1.11.4;
    // single-stage barrier_strength=1.0 MAP objective + 28x28 Hermite SExpAt
    // eigendecomposition): at w_opt = [1.980775, -2.054727] (MAP = 6362.42),
    // the smallest kept eigenvalue lambda_8(K) is 1.873423e-2 (engine:
    // 1.873767e-2, vs largest eigenvalue lambda_1(K) = sr(0)^2 = 2.0447e+03
    // for mutant h01).
    EXPECT_NEAR(hssvd_eig_kept_min, 1.873423e-2, 5.0e-6);
    EXPECT_LT(hssvd_eig_kept_min, 2.0447e+03 * 1.0e-4);
    EXPECT_DOUBLE_EQ(hssvd_eig_dropped_max, 0.0);
    EXPECT_EQ(engine->modelState(), 1u);
    EXPECT_EQ(ops, 294u);

    std::vector<double> hess(d * d, 0.0);
    ASSERT_EQ(engine->hessianChecked(2, x_ts.data(), x_ts.size(), z,
                                     hess.data(), hess.size(), nullptr),
              RGPOT_ENGINE_OK);
    const double bar1 = static_cast<double>(ops) * eps * scale;
    for (std::size_t row = 0; row < d; ++row) {
        double expected = 0.0;
        for (std::size_t col = 0; col < d; ++col) {
            expected += hess[row * d + col] * v[col];
        }
        EXPECT_LE(std::abs(hv[row] - expected), bar1);
    }

    // Outside kernel support returns RGPOT_ENGINE_ERR_OUTSIDE_SUPPORT;
    // non-finite query returns RGPOT_ENGINE_ERR_INVALID.
    const std::vector<double> outside(d, 0.0);
    EXPECT_EQ(engine->hessianActionChecked(2, outside.data(), outside.size(), z,
                                           v.data(), v.size(), hv.data(),
                                           hv.size(), nullptr, &ops, &scale),
              RGPOT_ENGINE_ERR_OUTSIDE_SUPPORT);
    std::vector<double> non_finite = x_ts;
    non_finite[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(engine->hessianActionChecked(
                  2, non_finite.data(), non_finite.size(), z, v.data(),
                  v.size(), hv.data(), hv.size(), nullptr, &ops, &scale),
              RGPOT_ENGINE_ERR_INVALID);

    // Surrogate phase evaluates without calling the oracle.
    RgpotEngineGprHint phase_hint{};
    phase_hint.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
    phase_hint.version = RGPOT_ENGINE_GPR_HINT_VERSION;
    phase_hint.kind = RGPOT_ENGINE_GPR_HINT_SET_PHASE;
    phase_hint.phase = RGPOT_GPR_PHASE_SURROGATE;
    std::vector<unsigned char> phase_msg(sizeof(phase_hint));
    std::memcpy(phase_msg.data(), &phase_hint, sizeof(phase_hint));
    ASSERT_EQ(engine->hint(phase_msg, err), RGPOT_ENGINE_OK) << err;

    std::vector<double> f_surr(d, 0.0);
    double e_surr = 0.0;
    ASSERT_EQ(engine->force(2, x_ts.data(), z, nullptr, f_surr.data(), &e_surr,
                            nullptr),
              RGPOT_ENGINE_OK);

    RgpotEngineGprStats stats{};
    ASSERT_EQ(engine->gprStats(stats), RGPOT_ENGINE_OK);
    EXPECT_EQ(stats.observations, 4u);
    EXPECT_EQ(stats.fits, 1u);
    EXPECT_EQ(stats.gp_hessians, 2u);
    EXPECT_EQ(stats.gp_predictions, 1u);
    EXPECT_EQ(stats.true_energy_calls, 0u);
    EXPECT_EQ(stats.true_gradient_calls, 0u);
}

TEST(GprEngineResidualPrior, SupportsNonCartesianAndHeterogeneousSystems)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    const gpr_model_config_t defaults = gpr_model_config_defaults();

    // 1D non-Cartesian coordinate system (n_coords = 1, n_atoms = 5).
    RgpotEngineGprResidualPrior hdr1{};
    hdr1.magic = RGPOT_ENGINE_GPR_RESIDUAL_PRIOR_MAGIC;
    hdr1.version = RGPOT_ENGINE_GPR_RESIDUAL_PRIOR_VERSION;
    hdr1.n_atoms = 5;
    hdr1.n_coords = 1;
    hdr1.hill_policy = RGPOT_GPR_HILL_GP;
    hdr1.has_gradient = 0;
    hdr1.has_atomic_nrs = 0;
    hdr1.reference_energy = 0.0;
    hdr1.sigma2 = defaults.sigma2;
    hdr1.jitter_sigma2 = defaults.jitter_sigma2;
    hdr1.magn_sigma2 = defaults.magn_sigma2;
    hdr1.const_sigma2 = defaults.const_sigma2;
    hdr1.prior_mu = defaults.prior_mu;
    hdr1.prior_nu = defaults.prior_nu;
    hdr1.prior_s2 = defaults.prior_s2;
    hdr1.optim_alg = defaults.optim_alg;
    hdr1.max_iter = defaults.max_iter;
    hdr1.tol_func = defaults.tol_func;
    hdr1.tol_sol = defaults.tol_sol;
    hdr1.report_level = defaults.report_level;
    hdr1.tp_hyperprior_a = defaults.tp_hyperprior_a;
    hdr1.tp_hyperprior_b = defaults.tp_hyperprior_b;
    hdr1.use_zbl_prior_mean = defaults.use_zbl_prior_mean;
    hdr1.use_ff_prior_mean = defaults.use_ff_prior_mean;

    const double x0_1d = 0.0;
    const double h0_1d = -2.0;

    // Mismatched n_atoms is rejected with a diagnostic message.
    {
        RgpotEngineGprResidualPrior bad_hdr = hdr1;
        bad_hdr.n_atoms = 999;
        std::vector<unsigned char> bad_cfg(sizeof(bad_hdr) +
                                           2 * sizeof(double));
        std::memcpy(bad_cfg.data(), &bad_hdr, sizeof(bad_hdr));
        std::memcpy(bad_cfg.data() + sizeof(bad_hdr), &x0_1d, sizeof(double));
        std::memcpy(bad_cfg.data() + sizeof(bad_hdr) + sizeof(double), &h0_1d,
                    sizeof(double));
        std::string bad_err;
        auto bad_eng = pot::EnginePotential::open(path, bad_cfg, bad_err);
        EXPECT_EQ(bad_eng, nullptr);
        EXPECT_NE(bad_err.find("n_atoms"), std::string::npos) << bad_err;
    }

    // Negative n_coords and non-finite saddle state are rejected at create.
    {
        RgpotEngineGprResidualPrior neg_hdr = hdr1;
        neg_hdr.n_coords = -2;
        std::vector<unsigned char> neg_cfg(sizeof(neg_hdr) +
                                           2 * sizeof(double));
        std::memcpy(neg_cfg.data(), &neg_hdr, sizeof(neg_hdr));
        std::memcpy(neg_cfg.data() + sizeof(neg_hdr), &x0_1d, sizeof(double));
        std::memcpy(neg_cfg.data() + sizeof(neg_hdr) + sizeof(double), &h0_1d,
                    sizeof(double));
        std::string neg_err;
        auto neg_eng = pot::EnginePotential::open(path, neg_cfg, neg_err);
        EXPECT_EQ(neg_eng, nullptr);
        EXPECT_NE(neg_err.find("n_coords"), std::string::npos) << neg_err;

        const double nan_val = std::numeric_limits<double>::quiet_NaN();
        std::vector<unsigned char> nan_cfg(sizeof(hdr1) + 2 * sizeof(double));
        std::memcpy(nan_cfg.data(), &hdr1, sizeof(hdr1));
        std::memcpy(nan_cfg.data() + sizeof(hdr1), &nan_val, sizeof(double));
        std::memcpy(nan_cfg.data() + sizeof(hdr1) + sizeof(double), &h0_1d,
                    sizeof(double));
        std::string nan_err;
        auto nan_eng = pot::EnginePotential::open(path, nan_cfg, nan_err);
        EXPECT_EQ(nan_eng, nullptr);
        EXPECT_NE(nan_err.find("finite"), std::string::npos) << nan_err;
    }

    std::vector<unsigned char> cfg1(sizeof(hdr1) + 2 * sizeof(double));
    std::memcpy(cfg1.data(), &hdr1, sizeof(hdr1));
    std::memcpy(cfg1.data() + sizeof(hdr1), &x0_1d, sizeof(double));
    std::memcpy(cfg1.data() + sizeof(hdr1) + sizeof(double), &h0_1d,
                sizeof(double));

    std::string err;
    auto eng1 = pot::EnginePotential::open(path, cfg1, err);
    ASSERT_NE(eng1, nullptr) << err;
    const int z_emb[5] = {1, 1, 1, 1, 1};
    const double xs_1d[3] = {-0.2, 0.0, 0.2};
    const double es_1d[3] = {-0.04, 0.0, -0.04};
    const double gs_1d[3] = {0.4, 0.0, -0.4};
    RgpotEngineGprHint hint1{};
    hint1.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
    hint1.version = RGPOT_ENGINE_GPR_HINT_VERSION;
    hint1.kind = RGPOT_ENGINE_GPR_HINT_LEARN_POINTS;
    hint1.n_points = 3;
    hint1.n_coords = 1;
    std::vector<unsigned char> msg1(sizeof(hint1) + 9 * sizeof(double));
    std::memcpy(msg1.data(), &hint1, sizeof(hint1));
    double* p1 = reinterpret_cast<double*>(msg1.data() + sizeof(hint1));
    std::copy(xs_1d, xs_1d + 3, p1);
    std::copy(es_1d, es_1d + 3, p1 + 3);
    std::copy(gs_1d, gs_1d + 3, p1 + 6);
    ASSERT_EQ(eng1->hint(msg1, err), RGPOT_ENGINE_OK) << err;

    const double q_1d = 0.05;
    const double v_1d = 1.0;
    double hv_1d = 0.0;
    double hess_1d = 0.0;
    unsigned long long ops_1d = 0;
    double scale_1d = 0.0;
    ASSERT_EQ(eng1->hessianActionChecked(5, &q_1d, 1, z_emb, &v_1d, 1, &hv_1d,
                                         1, nullptr, &ops_1d, &scale_1d),
              RGPOT_ENGINE_OK);
    ASSERT_EQ(eng1->hessianChecked(5, &q_1d, 1, z_emb, &hess_1d, 1, nullptr),
              RGPOT_ENGINE_OK);
    const double eps = std::numeric_limits<double>::epsilon();
    EXPECT_LE(std::abs(hv_1d - hess_1d),
              static_cast<double>(ops_1d) * eps * scale_1d);

    // 2D asymmetric surface f(x, y) = -x^2 + 2 y^2 + 0.5 (x^3 + y^3):
    // +y and -y have distinct energies, gradients, and curvatures, testing
    // injectivity and accuracy of the non-Cartesian coordinate embedding.
    RgpotEngineGprResidualPrior hdr2 = hdr1;
    hdr2.n_atoms = 5;
    hdr2.n_coords = 2;
    hdr2.sigma2 = 1.0e-8;
    hdr2.jitter_sigma2 = 1.0e-5;
    hdr2.tol_func = 1.0e-4;
    hdr2.tol_sol = 1.0e-4;
    const double x0_2d[2] = {0.0, 0.0};
    const double h0_2d[4] = {-2.0, 0.0, 0.0, 4.0};
    std::vector<unsigned char> cfg2(sizeof(hdr2) + 6 * sizeof(double));
    std::memcpy(cfg2.data(), &hdr2, sizeof(hdr2));
    std::memcpy(cfg2.data() + sizeof(hdr2), x0_2d, sizeof(x0_2d));
    std::memcpy(cfg2.data() + sizeof(hdr2) + sizeof(x0_2d), h0_2d,
                sizeof(h0_2d));
    auto eng2 = pot::EnginePotential::open(path, cfg2, err);
    ASSERT_NE(eng2, nullptr) << err;

    const double pts_2d[5][2] = {
        {0.0, 0.0}, {0.2, 0.0}, {-0.2, 0.0}, {0.0, 0.2}, {0.0, -0.2}};
    std::vector<double> xs_2d;
    std::vector<double> es_2d;
    std::vector<double> gs_2d;
    for (const auto& pt: pts_2d) {
        const double x = pt[0];
        const double y = pt[1];
        xs_2d.push_back(x);
        xs_2d.push_back(y);
        es_2d.push_back(-x * x + 2.0 * y * y + 0.5 * (x * x * x + y * y * y));
        gs_2d.push_back(-2.0 * x + 1.5 * x * x);
        gs_2d.push_back(4.0 * y + 1.5 * y * y);
    }
    RgpotEngineGprHint hint2{};
    hint2.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
    hint2.version = RGPOT_ENGINE_GPR_HINT_VERSION;
    hint2.kind = RGPOT_ENGINE_GPR_HINT_LEARN_POINTS;
    hint2.n_points = 5;
    hint2.n_coords = 2;
    std::vector<unsigned char> msg2(sizeof(hint2) + 25 * sizeof(double));
    std::memcpy(msg2.data(), &hint2, sizeof(hint2));
    double* p2 = reinterpret_cast<double*>(msg2.data() + sizeof(hint2));
    std::copy(xs_2d.begin(), xs_2d.end(), p2);
    std::copy(es_2d.begin(), es_2d.end(), p2 + 10);
    std::copy(gs_2d.begin(), gs_2d.end(), p2 + 15);
    ASSERT_EQ(eng2->hint(msg2, err), RGPOT_ENGINE_OK) << err;

    RgpotEngineGprHint phase_surr{};
    phase_surr.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
    phase_surr.version = RGPOT_ENGINE_GPR_HINT_VERSION;
    phase_surr.kind = RGPOT_ENGINE_GPR_HINT_SET_PHASE;
    phase_surr.phase = RGPOT_GPR_PHASE_SURROGATE;
    std::vector<unsigned char> phase_msg(sizeof(phase_surr));
    std::memcpy(phase_msg.data(), &phase_surr, sizeof(phase_surr));
    ASSERT_EQ(eng2->hint(phase_msg, err), RGPOT_ENGINE_OK) << err;

    const double q_pos[2] = {0.0, 0.2};
    const double q_neg[2] = {0.0, -0.2};
    double f_pos[2] = {0.0, 0.0};
    double f_neg[2] = {0.0, 0.0};
    double e_pos = 0.0;
    double e_neg = 0.0;
    ASSERT_EQ(eng2->force(5, q_pos, z_emb, nullptr, f_pos, &e_pos, nullptr),
              RGPOT_ENGINE_OK);
    ASSERT_EQ(eng2->force(5, q_neg, z_emb, nullptr, f_neg, &e_neg, nullptr),
              RGPOT_ENGINE_OK);
    // Golden GP posterior on this five-point embedded surface, not the
    // analytic values 0.084 / 0.076 / 0.86 / -0.74.
    EXPECT_NEAR(e_pos, 0.083999162, 5.0e-6);
    EXPECT_NEAR(e_neg, 0.076000847, 5.0e-6);
    EXPECT_GT(e_pos, e_neg);
    EXPECT_NEAR(-f_pos[1], 0.859999203, 5.0e-6);
    EXPECT_NEAR(-f_neg[1], -0.740000784, 5.0e-6);

    const double qh_pos[2] = {0.0, 0.1};
    const double qh_neg[2] = {0.0, -0.1};
    double h_pos[4] = {0.0, 0.0, 0.0, 0.0};
    double h_neg[4] = {0.0, 0.0, 0.0, 0.0};
    ASSERT_EQ(eng2->hessianChecked(5, qh_pos, 2, z_emb, h_pos, 4, nullptr),
              RGPOT_ENGINE_OK);
    ASSERT_EQ(eng2->hessianChecked(5, qh_neg, 2, z_emb, h_neg, 4, nullptr),
              RGPOT_ENGINE_OK);
#ifdef USE_RGMIN
    // Golden GP posterior from the rgmin hyperparameter fit, not the
    // analytic curvatures 4.3 and 3.7.
    EXPECT_NEAR(h_pos[3], 4.435632142, 5.0e-6);
    EXPECT_NEAR(h_neg[3], 3.568679414, 5.0e-6);
#else
    // Builtin SCG stops inside tol_sol at a different hyperparameter
    // point. The cubic residual still puts +y above the reference
    // curvature 4 and -y below it.
    EXPECT_GT(h_pos[3], 4.0);
    EXPECT_LT(h_neg[3], 4.0);
#endif
    EXPECT_GT(h_pos[3] - h_neg[3], 0.3);

    // Batch-order insensitivity: staged learning with an intermediate fit on a
    // narrower subset must produce the identical posterior to all-at-once
    // learning of the same 5 observations.
    auto eng2_staged = pot::EnginePotential::open(path, cfg2, err);
    ASSERT_NE(eng2_staged, nullptr) << err;
    {
        RgpotEngineGprHint h_batch1{};
        h_batch1.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
        h_batch1.version = RGPOT_ENGINE_GPR_HINT_VERSION;
        h_batch1.kind = RGPOT_ENGINE_GPR_HINT_LEARN_POINTS;
        h_batch1.n_points = 2;
        h_batch1.n_coords = 2;
        std::vector<unsigned char> m_b1(sizeof(h_batch1) + 10 * sizeof(double));
        std::memcpy(m_b1.data(), &h_batch1, sizeof(h_batch1));
        double* pb1 = reinterpret_cast<double*>(m_b1.data() + sizeof(h_batch1));
        std::copy(xs_2d.begin(), xs_2d.begin() + 4, pb1);
        std::copy(es_2d.begin(), es_2d.begin() + 2, pb1 + 4);
        std::copy(gs_2d.begin(), gs_2d.begin() + 4, pb1 + 6);
        ASSERT_EQ(eng2_staged->hint(m_b1, err), RGPOT_ENGINE_OK) << err;
        ASSERT_EQ(eng2_staged->hint(phase_msg, err), RGPOT_ENGINE_OK) << err;
        double f_tmp[2] = {0.0, 0.0};
        double e_tmp = 0.0;
        ASSERT_EQ(eng2_staged->force(5, q_pos, z_emb, nullptr, f_tmp, &e_tmp,
                                     nullptr),
                  RGPOT_ENGINE_OK);

        RgpotEngineGprHint h_batch2{};
        h_batch2.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
        h_batch2.version = RGPOT_ENGINE_GPR_HINT_VERSION;
        h_batch2.kind = RGPOT_ENGINE_GPR_HINT_LEARN_POINTS;
        h_batch2.n_points = 3;
        h_batch2.n_coords = 2;
        std::vector<unsigned char> m_b2(sizeof(h_batch2) + 15 * sizeof(double));
        std::memcpy(m_b2.data(), &h_batch2, sizeof(h_batch2));
        double* pb2 = reinterpret_cast<double*>(m_b2.data() + sizeof(h_batch2));
        std::copy(xs_2d.begin() + 4, xs_2d.end(), pb2);
        std::copy(es_2d.begin() + 2, es_2d.end(), pb2 + 6);
        std::copy(gs_2d.begin() + 4, gs_2d.end(), pb2 + 9);
        ASSERT_EQ(eng2_staged->hint(m_b2, err), RGPOT_ENGINE_OK) << err;

        double f_pos_staged[2] = {0.0, 0.0};
        double e_pos_staged = 0.0;
        double h_pos_staged[4] = {0.0, 0.0, 0.0, 0.0};
        ASSERT_EQ(eng2_staged->force(5, q_pos, z_emb, nullptr, f_pos_staged,
                                     &e_pos_staged, nullptr),
                  RGPOT_ENGINE_OK);
        ASSERT_EQ(eng2_staged->hessianChecked(5, qh_pos, 2, z_emb, h_pos_staged,
                                              4, nullptr),
                  RGPOT_ENGINE_OK);
        EXPECT_DOUBLE_EQ(e_pos_staged, e_pos);
        EXPECT_DOUBLE_EQ(f_pos_staged[0], f_pos[0]);
        EXPECT_DOUBLE_EQ(f_pos_staged[1], f_pos[1]);
        for (int k = 0; k < 4; ++k) {
            EXPECT_DOUBLE_EQ(h_pos_staged[k], h_pos[k]);
        }

        // Adding an outlier point at (0, 0.6) shifts max_abs well above rms and
        // requires the kEmbedScaleFactor*(d + kEmbedAnchors)*(rms + max_abs)
        // separation to keep the inverse-distance embedding in the linear
        // regime without collapsing resolution.
        const double x_out[2] = {0.0, 0.6};
        const double e_out_pt = 2.0 * 0.36 + 0.5 * 0.216;
        const double g_out_pt[2] = {0.0, 4.0 * 0.6 + 1.5 * 0.36};
        RgpotEngineGprHint h_out{};
        h_out.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
        h_out.version = RGPOT_ENGINE_GPR_HINT_VERSION;
        h_out.kind = RGPOT_ENGINE_GPR_HINT_LEARN_POINTS;
        h_out.n_points = 1;
        h_out.n_coords = 2;
        std::vector<unsigned char> m_out(sizeof(h_out) + 5 * sizeof(double));
        std::memcpy(m_out.data(), &h_out, sizeof(h_out));
        double* pout = reinterpret_cast<double*>(m_out.data() + sizeof(h_out));
        std::copy(x_out, x_out + 2, pout);
        pout[2] = e_out_pt;
        std::copy(g_out_pt, g_out_pt + 2, pout + 3);
        ASSERT_EQ(eng2->hint(m_out, err), RGPOT_ENGINE_OK) << err;
        const double q_out[2] = {0.0, 0.35};
        double h_out_q[4] = {0.0, 0.0, 0.0, 0.0};
        ASSERT_EQ(eng2->hessianChecked(5, q_out, 2, z_emb, h_out_q, 4, nullptr),
                  RGPOT_ENGINE_OK);
        // Golden from scripts/verify_goldens.py (numpy=1.26.4, scipy=1.11.4;
        // simplex embedding L = 66.4945, single-stage barrier_strength=1.0 MAP
        // objective on FPS subset {1..5} -> w_opt = [1.965041, -9.462927],
        // MAP = 36.1182, analytical posterior Hessian on all 6 rows):
        // H_yy(0, 0.35) = 5.058210722.
        EXPECT_NEAR(h_out_q[3], 5.058210722, 5.0e-6);
    }
}

namespace {

RgpotEngineGprResidualPrior makeResidualPriorHeader1d()
{
    const gpr_model_config_t defaults = gpr_model_config_defaults();
    RgpotEngineGprResidualPrior h{};
    h.magic = RGPOT_ENGINE_GPR_RESIDUAL_PRIOR_MAGIC;
    h.version = RGPOT_ENGINE_GPR_RESIDUAL_PRIOR_VERSION;
    h.n_atoms = 5;
    h.n_coords = 1;
    h.hill_policy = RGPOT_GPR_HILL_GP;
    h.sigma2 = defaults.sigma2;
    h.jitter_sigma2 = defaults.jitter_sigma2;
    h.magn_sigma2 = defaults.magn_sigma2;
    h.const_sigma2 = defaults.const_sigma2;
    h.prior_mu = defaults.prior_mu;
    h.prior_nu = defaults.prior_nu;
    h.prior_s2 = defaults.prior_s2;
    h.optim_alg = defaults.optim_alg;
    h.max_iter = defaults.max_iter;
    h.tol_func = defaults.tol_func;
    h.tol_sol = defaults.tol_sol;
    h.report_level = defaults.report_level;
    h.tp_hyperprior_a = defaults.tp_hyperprior_a;
    h.tp_hyperprior_b = defaults.tp_hyperprior_b;
    h.use_zbl_prior_mean = defaults.use_zbl_prior_mean;
    h.use_ff_prior_mean = defaults.use_ff_prior_mean;
    return h;
}

std::vector<unsigned char> makeResidualPriorConfig1d(
    const RgpotEngineGprResidualPrior& h, double x0, double h0)
{
    std::vector<unsigned char> c(sizeof(h) + 2 * sizeof(double));
    std::memcpy(c.data(), &h, sizeof(h));
    std::memcpy(c.data() + sizeof(h), &x0, sizeof(double));
    std::memcpy(c.data() + sizeof(h) + sizeof(double), &h0, sizeof(double));
    return c;
}

std::vector<unsigned char> makeLearnHint1d(const std::vector<double>& xs,
                                           const std::vector<double>& es,
                                           const std::vector<double>& gs)
{
    RgpotEngineGprHint hint{};
    hint.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
    hint.version = RGPOT_ENGINE_GPR_HINT_VERSION;
    hint.kind = RGPOT_ENGINE_GPR_HINT_LEARN_POINTS;
    hint.n_points = static_cast<long>(es.size());
    hint.n_coords = 1;
    std::vector<unsigned char> m(
        sizeof(hint) + (xs.size() + es.size() + gs.size()) * sizeof(double));
    std::memcpy(m.data(), &hint, sizeof(hint));
    double* p = reinterpret_cast<double*>(m.data() + sizeof(hint));
    std::copy(xs.begin(), xs.end(), p);
    std::copy(es.begin(), es.end(), p + xs.size());
    std::copy(gs.begin(), gs.end(), p + xs.size() + es.size());
    return m;
}

int runLearnHint1d(const std::string& path, const std::vector<double>& xs,
                   const std::vector<double>& es, const std::vector<double>& gs,
                   unsigned long long& obs, std::string& err)
{
    auto eng = pot::EnginePotential::open(
        path, makeResidualPriorConfig1d(makeResidualPriorHeader1d(), 0.0, -2.0),
        err);
    if (!eng) return -100;
    const int rc = eng->hint(makeLearnHint1d(xs, es, gs), err);
    RgpotEngineGprStats st{};
    eng->gprStats(st);
    obs = st.observations;
    return rc;
}

}  // namespace

TEST(GprEngineResidualPrior,
     RejectsNonFiniteHyperparametersAndLearnInputsAndDegenerateScales)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    const double nan_val = std::numeric_limits<double>::quiet_NaN();

    // Non-finite sigma2 in the residual prior header is rejected at create.
    {
        auto h = makeResidualPriorHeader1d();
        h.sigma2 = nan_val;
        std::string err;
        auto eng = pot::EnginePotential::open(
            path, makeResidualPriorConfig1d(h, 0.0, -2.0), err);
        EXPECT_EQ(eng, nullptr);
        EXPECT_NE(err.find("finite"), std::string::npos) << err;
    }

    // Non-finite energy, gradient, or coordinate in LEARN_POINTS is rejected
    // before any observation is recorded.
    {
        unsigned long long obs = 99;
        std::string err;
        EXPECT_NE(
            runLearnHint1d(path, {-0.2, 0.0, 0.2}, {-0.04, nan_val, -0.04},
                           {0.4, 0.0, -0.4}, obs, err),
            RGPOT_ENGINE_OK);
        EXPECT_EQ(obs, 0u);
        EXPECT_NE(err.find("finite energies"), std::string::npos) << err;
    }
    {
        unsigned long long obs = 99;
        std::string err;
        EXPECT_NE(runLearnHint1d(path, {-0.2, 0.0, 0.2}, {-0.04, 0.0, -0.04},
                                 {0.4, nan_val, -0.4}, obs, err),
                  RGPOT_ENGINE_OK);
        EXPECT_EQ(obs, 0u);
        EXPECT_NE(err.find("finite coordinates and gradients"),
                  std::string::npos)
            << err;
    }
    {
        unsigned long long obs = 99;
        std::string err;
        EXPECT_NE(
            runLearnHint1d(path, {-0.2, nan_val, 0.2}, {-0.04, 0.0, -0.04},
                           {0.4, 0.0, -0.4}, obs, err),
            RGPOT_ENGINE_OK);
        EXPECT_EQ(obs, 0u);
        EXPECT_NE(err.find("finite coordinates and gradients"),
                  std::string::npos)
            << err;
    }

    // Zero coordinate spread (single observation at x_ts) fails closed with
    // RGPOT_ENGINE_ERR_INVALID when fitting the embedded model.
    {
        std::string err;
        auto eng = pot::EnginePotential::open(
            path,
            makeResidualPriorConfig1d(makeResidualPriorHeader1d(), 0.0, -2.0),
            err);
        ASSERT_NE(eng, nullptr) << err;
        ASSERT_EQ(eng->hint(makeLearnHint1d({0.0}, {0.0}, {0.0}), err),
                  RGPOT_ENGINE_OK)
            << err;
        const int z[5] = {1, 1, 1, 1, 1};
        const double q = 0.05;
        const double v = 1.0;
        double hv = 0.0;
        double scale = 0.0;
        unsigned long long ops = 0;
        EXPECT_EQ(eng->hessianActionChecked(5, &q, 1, z, &v, 1, &hv, 1, nullptr,
                                            &ops, &scale),
                  RGPOT_ENGINE_ERR_INVALID);
    }

    // A finite coordinate whose saddle residual overflows is rejected
    // before the row is stored.
    {
        std::string err;
        auto eng = pot::EnginePotential::open(
            path,
            makeResidualPriorConfig1d(makeResidualPriorHeader1d(), -1.0e308,
                                      -2.0),
            err);
        ASSERT_NE(eng, nullptr) << err;
        EXPECT_EQ(eng->hint(makeLearnHint1d({1.0e308}, {0.0}, {0.0}), err),
                  RGPOT_ENGINE_ERR_INVALID);
        EXPECT_NE(err.find("residual energy is not finite"), std::string::npos)
            << err;
        RgpotEngineGprStats st{};
        ASSERT_EQ(eng->gprStats(st), RGPOT_ENGINE_OK);
        EXPECT_EQ(st.observations, 0u);
    }

    // Overflowing saddle energy, gradient, Hessian, and Hessian-action outputs
    // fail closed with RGPOT_ENGINE_ERR_EVAL without mutating stats.
    {
        std::string err;
        auto h = makeResidualPriorHeader1d();
        h.reference_energy = 1.0e308;
        auto eng = pot::EnginePotential::open(
            path, makeResidualPriorConfig1d(h, 0.0, 1.0e308), err);
        ASSERT_NE(eng, nullptr) << err;
        RgpotEngineGprHint phase_hint{};
        phase_hint.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
        phase_hint.version = RGPOT_ENGINE_GPR_HINT_VERSION;
        phase_hint.kind = RGPOT_ENGINE_GPR_HINT_SET_PHASE;
        phase_hint.phase = RGPOT_GPR_PHASE_SURROGATE;
        phase_hint.n_coords = 1;
        std::vector<unsigned char> phase_msg(sizeof(phase_hint));
        std::memcpy(phase_msg.data(), &phase_hint, sizeof(phase_hint));
        ASSERT_EQ(eng->hint(phase_msg, err), RGPOT_ENGINE_OK) << err;

        const int z[5] = {1, 1, 1, 1, 1};
        const double q = 2.0;
        double e_out = 0.0;
        double f_out = 0.0;
        EXPECT_EQ(
            eng->forceBatch(1, 5, &q, z, nullptr, &f_out, &e_out, nullptr),
            RGPOT_ENGINE_ERR_EVAL);
        EXPECT_NE(eng->lastError().find("non-finite energy"), std::string::npos)
            << eng->lastError();

        auto h_grad = makeResidualPriorHeader1d();
        h_grad.has_gradient = 1;
        h_grad.reference_energy = -1.5e308;
        std::vector<unsigned char> cfg_grad(sizeof(h_grad) +
                                            3 * sizeof(double));
        const double x0_grad = 0.0;
        const double g0_grad = 1.0e308;
        const double h0_grad = 1.0e308;
        std::memcpy(cfg_grad.data(), &h_grad, sizeof(h_grad));
        std::memcpy(cfg_grad.data() + sizeof(h_grad), &x0_grad, sizeof(double));
        std::memcpy(cfg_grad.data() + sizeof(h_grad) + sizeof(double), &g0_grad,
                    sizeof(double));
        std::memcpy(cfg_grad.data() + sizeof(h_grad) + 2 * sizeof(double),
                    &h0_grad, sizeof(double));
        auto eng_grad = pot::EnginePotential::open(path, cfg_grad, err);
        ASSERT_NE(eng_grad, nullptr) << err;
        ASSERT_EQ(eng_grad->hint(phase_msg, err), RGPOT_ENGINE_OK) << err;
        const double q_grad = 1.0;
        EXPECT_EQ(eng_grad->forceBatch(1, 5, &q_grad, z, nullptr, &f_out,
                                       &e_out, nullptr),
                  RGPOT_ENGINE_ERR_EVAL);
        EXPECT_NE(eng_grad->lastError().find("non-finite gradient"),
                  std::string::npos)
            << eng_grad->lastError();

        const double v = 2.0;
        double hv = 0.0;
        double scale = 0.0;
        unsigned long long ops = 0;
        EXPECT_EQ(eng->hessianActionChecked(5, &q, 1, z, &v, 1, &hv, 1, nullptr,
                                            &ops, &scale),
                  RGPOT_ENGINE_ERR_EVAL);
        EXPECT_NE(eng->lastError().find("non-finite Hessian action"),
                  std::string::npos)
            << eng->lastError();

        auto eng_hess = pot::EnginePotential::open(
            path,
            makeResidualPriorConfig1d(makeResidualPriorHeader1d(), 0.0,
                                      1.79e308),
            err);
        ASSERT_NE(eng_hess, nullptr) << err;
        ASSERT_EQ(eng_hess->hint(
                      makeLearnHint1d({-0.2, 0.0, 0.2}, {8.0e306, 0.0, 8.0e306},
                                      {-8.0e307, 0.0, 8.0e307}),
                      err),
                  RGPOT_ENGINE_OK)
            << err;
        const double q0 = 0.0;
        double h_val = 0.0;
        EXPECT_EQ(eng_hess->hessianChecked(5, &q0, 1, z, &h_val, 1, nullptr),
                  RGPOT_ENGINE_ERR_EVAL);
        EXPECT_NE(eng_hess->lastError().find("non-finite Hessian"),
                  std::string::npos)
            << eng_hess->lastError();

        RgpotEngineGprStats st{};
        eng_hess->gprStats(st);
        EXPECT_EQ(st.gp_hessians, 0u);
    }
}

}  // namespace

TEST(GprEngineResidualPrior, RejectsAConfigWhosePayloadSizeOverflows)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    // n_coords = 2^61 is not a multiple of 3, so the embedded layout applies
    // and n_atoms = ceil(2^61 / 3) + 4 is consistent with it. Then d * d and
    // (d + d * d) * sizeof(double) both wrap to zero modulo 2^64, so an
    // unchecked total equals the header size and a header-only buffer would
    // pass the length check with 2^61 payload doubles left to read.
    const std::size_t d = std::size_t{1} << 61;
    auto h = makeResidualPriorHeader1d();
    h.n_coords = static_cast<long>(d);
    h.n_atoms = static_cast<long>(d / 3 + 1 + 4);
    std::vector<unsigned char> cfg(sizeof(h));
    std::memcpy(cfg.data(), &h, sizeof(h));
    std::string err;
    auto eng = pot::EnginePotential::open(path, cfg, err);
    EXPECT_EQ(eng, nullptr);
    EXPECT_NE(err.find("overflows"), std::string::npos) << err;

    // n_coords = 0 takes d = 3 n_atoms, which overflows for this n_atoms.
    auto h_atoms = makeResidualPriorHeader1d();
    h_atoms.n_coords = 0;
    h_atoms.n_atoms = std::numeric_limits<long>::max();
    std::vector<unsigned char> cfg_atoms(sizeof(h_atoms));
    std::memcpy(cfg_atoms.data(), &h_atoms, sizeof(h_atoms));
    auto eng_atoms = pot::EnginePotential::open(path, cfg_atoms, err);
    EXPECT_EQ(eng_atoms, nullptr);
    EXPECT_NE(err.find("overflows"), std::string::npos) << err;
}

namespace {

int ljOracle(void* ctx, long nAtoms, const double* positions,
             const int* atomicNrs, double* forces, double* energy,
             const double* box)
{
    (void)atomicNrs;
    (void)box;
    if (nAtoms != 2) return -1;
    ++*static_cast<int*>(ctx);
    std::vector<double> g;
    ljEnergyGradient(positions, *energy, g);
    if (forces != nullptr) {
        for (std::size_t i = 0; i < g.size(); ++i)
            forces[i] = -g[i];
    }
    return 0;
}

std::vector<unsigned char> phaseHint(int phase)
{
    RgpotEngineGprHint hint{};
    hint.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
    hint.version = RGPOT_ENGINE_GPR_HINT_VERSION;
    hint.kind = RGPOT_ENGINE_GPR_HINT_SET_PHASE;
    hint.phase = phase;
    std::vector<unsigned char> msg(sizeof(hint));
    std::memcpy(msg.data(), &hint, sizeof(hint));
    return msg;
}

struct HillOutcome {
    int oracle_calls = 0;
    unsigned long long observations_entering = 0;
    unsigned long long observations_after = 0;
    unsigned long long true_energy_calls = 0;
    int orbit_hessian_rc = 0;
    int hill_hessian_rc = 0;
    int hill_action_rc = 0;
    std::string hill_error;
};

/// Learns four LJ dimer geometries at the saddle, reads the Orbit
/// curvature, then enters the Hill phase and evaluates one geometry with
/// force and two with forceBatch through the oracle before asking for
/// Hill curvature.
HillOutcome runHillPhase(const std::string& path, int hill_policy)
{
    HillOutcome out;
    const std::size_t d = 6;
    const std::vector<double> x_ts = {0.0, 0.0, 0.0, 1.2, 0.02, 0.0};
    std::vector<double> h_ts(d * d, 0.0);
    for (std::size_t i = 0; i < d; ++i) {
        h_ts[i * d + i] = static_cast<double>(i + 1);
    }
    std::string err;
    auto engine = pot::EnginePotential::open(
        path, buildResidualConfig(2, x_ts, 0.0, h_ts, hill_policy), err);
    EXPECT_NE(engine, nullptr) << err;
    if (!engine) return out;
    RgpotEngineCallbacks cb{};
    cb.ctx = &out.oracle_calls;
    cb.oracle = ljOracle;
    EXPECT_EQ(engine->setCallbacks(cb), RGPOT_ENGINE_OK);

    const int z[2] = {1, 1};
    for (int i = 0; i < 4; ++i) {
        const double bond = 1.0 + 0.15 * static_cast<double>(i);
        const double lat = 0.05 * static_cast<double>(i);
        const std::vector<double> x = {0.0, 0.0, 0.0, bond, lat, 0.0};
        std::vector<double> f(d, 0.0);
        double e = 0.0;
        EXPECT_EQ(engine->force(2, x.data(), z, nullptr, f.data(), &e, nullptr),
                  RGPOT_ENGINE_OK)
            << engine->lastError();
    }
    EXPECT_EQ(engine->hint(phaseHint(RGPOT_GPR_PHASE_ORBIT), err),
              RGPOT_ENGINE_OK)
        << err;
    std::vector<double> hess(d * d, 0.0);
    out.orbit_hessian_rc = engine->hessianChecked(
        2, x_ts.data(), x_ts.size(), z, hess.data(), hess.size(), nullptr);

    EXPECT_EQ(engine->hint(phaseHint(RGPOT_GPR_PHASE_HILL), err),
              RGPOT_ENGINE_OK)
        << err;
    RgpotEngineGprStats st{};
    EXPECT_EQ(engine->gprStats(st), RGPOT_ENGINE_OK);
    out.observations_entering = st.observations;

    const std::vector<double> x_hill = {0.0, 0.0, 0.0, 1.3, 0.08, 0.0};
    std::vector<double> f(d, 0.0);
    double e = 0.0;
    EXPECT_EQ(
        engine->force(2, x_hill.data(), z, nullptr, f.data(), &e, nullptr),
        RGPOT_ENGINE_OK)
        << engine->lastError();
    const std::vector<double> x_batch = {0.0, 0.0, 0.0, 1.25, 0.1,  0.0,
                                         0.0, 0.0, 0.0, 1.35, 0.03, 0.0};
    std::vector<double> f_batch(2 * d, 0.0);
    double e_batch[2] = {0.0, 0.0};
    EXPECT_EQ(engine->forceBatch(2, 2, x_batch.data(), z, nullptr,
                                 f_batch.data(), e_batch, nullptr),
              RGPOT_ENGINE_OK)
        << engine->lastError();

    out.hill_hessian_rc = engine->hessianChecked(
        2, x_hill.data(), x_hill.size(), z, hess.data(), hess.size(), nullptr);
    if (out.hill_hessian_rc != RGPOT_ENGINE_OK) {
        out.hill_error = engine->lastError();
    }
    const std::vector<double> v = {0.3, -0.7, 0.2, 0.5, 1.1, -0.4};
    std::vector<double> hv(d, 0.0);
    unsigned long long ops = 0;
    double scale = 0.0;
    out.hill_action_rc = engine->hessianActionChecked(
        2, x_hill.data(), x_hill.size(), z, v.data(), v.size(), hv.data(),
        hv.size(), nullptr, &ops, &scale);

    EXPECT_EQ(engine->gprStats(st), RGPOT_ENGINE_OK);
    out.observations_after = st.observations;
    out.true_energy_calls = st.true_energy_calls;
    return out;
}

}  // namespace

namespace {

// maybeDiagnoseHssvd prints one line per process. The curvature contract
// reads that line, so this test is registered after it.
TEST(GprEngineResidualPrior, SurrogateForceReportsPredictiveVariance)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    ASSERT_NE(handle, nullptr) << dlerror();

    using create_fn =
        RgpotEnginePot* (*)(const void*, std::size_t, char*, std::size_t);
    using destroy_fn = void (*)(RgpotEnginePot*);
    using hint_fn =
        int (*)(RgpotEnginePot*, const void*, std::size_t, char*, std::size_t);
    using force_fn = int (*)(RgpotEnginePot*, long, const double*, const int*,
                             double*, double*, double*, const double*,
                             rgpot_engine_coord_transform, void*);
    using batch_fn = int (*)(
        RgpotEnginePot*, long, long, const double*, const int*, double*,
        double*, double*, const double*, rgpot_engine_coord_transform, void*);
    using var_fn = int (*)(RgpotEnginePot*, long, long, const double*,
                           std::size_t, const int*, double*, std::size_t,
                           double*, std::size_t, const double*);
    using cb_fn = int (*)(RgpotEnginePot*, const RgpotEngineCallbacks*);
    using err_fn = std::size_t (*)(const RgpotEnginePot*, char*, std::size_t);

    auto create =
        reinterpret_cast<create_fn>(dlsym(handle, "rgpot_engine_create"));
    auto destroy =
        reinterpret_cast<destroy_fn>(dlsym(handle, "rgpot_engine_destroy"));
    auto hint = reinterpret_cast<hint_fn>(dlsym(handle, "rgpot_engine_hint"));
    auto force =
        reinterpret_cast<force_fn>(dlsym(handle, "rgpot_engine_force"));
    auto batch =
        reinterpret_cast<batch_fn>(dlsym(handle, "rgpot_engine_force_batch"));
    auto variance = reinterpret_cast<var_fn>(
        dlsym(handle, "rgpot_engine_predict_variance_checked"));
    auto set_callbacks =
        reinterpret_cast<cb_fn>(dlsym(handle, "rgpot_engine_set_callbacks"));
    auto last_error =
        reinterpret_cast<err_fn>(dlsym(handle, "rgpot_engine_last_error"));
    ASSERT_NE(create, nullptr);
    ASSERT_NE(destroy, nullptr);
    ASSERT_NE(hint, nullptr);
    ASSERT_NE(force, nullptr);
    ASSERT_NE(batch, nullptr);
    ASSERT_NE(variance, nullptr);
    ASSERT_NE(set_callbacks, nullptr);
    ASSERT_NE(last_error, nullptr);

    struct Guard {
        destroy_fn destroy = nullptr;
        RgpotEnginePot* pot = nullptr;
        err_fn last_error = nullptr;
        ~Guard()
        {
            if (pot != nullptr && destroy != nullptr) destroy(pot);
        }
        std::string error() const
        {
            char buf[256] = {0};
            if (pot != nullptr && last_error != nullptr) {
                last_error(pot, buf, sizeof buf);
            }
            return buf;
        }
    } guard{destroy, nullptr, last_error};

    const std::size_t d = 6;
    const std::vector<double> x_ts = {0.0, 0.0, 0.0, 1.2, 0.02, 0.0};
    std::vector<double> h_ts(d * d, 0.0);
    for (std::size_t i = 0; i < d; ++i) {
        h_ts[i * d + i] = static_cast<double>(i + 1);
    }
    const auto cfg = buildResidualConfig(2, x_ts, 0.0, h_ts, RGPOT_GPR_HILL_GP);
    char buf[256] = {0};
    guard.pot = create(cfg.data(), cfg.size(), buf, sizeof buf);
    ASSERT_NE(guard.pot, nullptr) << buf;

    int calls = 0;
    RgpotEngineCallbacks cb{};
    cb.ctx = &calls;
    cb.oracle = ljOracle;
    ASSERT_EQ(set_callbacks(guard.pot, &cb), RGPOT_ENGINE_OK);

    const int z[2] = {1, 1};
    for (int i = 0; i < 4; ++i) {
        const double bond = 1.0 + 0.15 * static_cast<double>(i);
        const double lat = 0.05 * static_cast<double>(i);
        const std::vector<double> x = {0.0, 0.0, 0.0, bond, lat, 0.0};
        std::vector<double> f(d, 0.0);
        double energy = 0.0;
        double reported = -1.0;
        ASSERT_EQ(force(guard.pot, 2, x.data(), z, f.data(), &energy, &reported,
                        nullptr, nullptr, nullptr),
                  RGPOT_ENGINE_OK)
            << guard.error();
        EXPECT_DOUBLE_EQ(reported, 0.0);
    }
    const std::vector<double> x_batch = {0.0, 0.0, 0.0, 1.25, 0.1,  0.0,
                                         0.0, 0.0, 0.0, 1.35, 0.03, 0.0};
    std::vector<double> f_batch(2 * d, 0.0);
    double e_batch[2] = {0.0, 0.0};
    double v_batch[2] = {-1.0, -1.0};
    ASSERT_EQ(batch(guard.pot, 2, 2, x_batch.data(), z, f_batch.data(), e_batch,
                    v_batch, nullptr, nullptr, nullptr),
              RGPOT_ENGINE_OK)
        << guard.error();
    EXPECT_DOUBLE_EQ(v_batch[0], 0.0);
    EXPECT_DOUBLE_EQ(v_batch[1], 0.0);
    EXPECT_EQ(calls, 6);

    const auto phase = phaseHint(RGPOT_GPR_PHASE_SURROGATE);
    ASSERT_EQ(hint(guard.pot, phase.data(), phase.size(), buf, sizeof buf),
              RGPOT_ENGINE_OK)
        << buf;

    const std::vector<double> query = {0.0, 0.0, 0.0, 1.7, 0.25, 0.0};
    std::vector<double> f_surr(d, 0.0);
    double e_surr = 0.0;
    double reported = -1.0;
    ASSERT_EQ(force(guard.pot, 2, query.data(), z, f_surr.data(), &e_surr,
                    &reported, nullptr, nullptr, nullptr),
              RGPOT_ENGINE_OK)
        << guard.error();
    double checked = -1.0;
    std::vector<double> checked_g(d, -1.0);
    ASSERT_EQ(variance(guard.pot, 1, 2, query.data(), query.size(), z, &checked,
                       1, checked_g.data(), checked_g.size(), nullptr),
              RGPOT_ENGINE_OK)
        << guard.error();
    EXPECT_TRUE(std::isfinite(reported));
    EXPECT_GT(reported, 0.0);
    EXPECT_DOUBLE_EQ(reported, checked);

    const std::vector<double> queries = {0.0, 0.0, 0.0, 1.65, 0.22, 0.0,
                                         0.0, 0.0, 0.0, 0.95, -0.2, 0.0};
    std::vector<double> f_many(2 * d, 0.0);
    double e_many[2] = {0.0, 0.0};
    double v_many[2] = {-1.0, -1.0};
    ASSERT_EQ(batch(guard.pot, 2, 2, queries.data(), z, f_many.data(), e_many,
                    v_many, nullptr, nullptr, nullptr),
              RGPOT_ENGINE_OK)
        << guard.error();
    double checked_e[2] = {-1.0, -1.0};
    std::vector<double> checked_bg(2 * d, -1.0);
    ASSERT_EQ(
        variance(guard.pot, 2, 2, queries.data(), queries.size(), z, checked_e,
                 2, checked_bg.data(), checked_bg.size(), nullptr),
        RGPOT_ENGINE_OK)
        << guard.error();
    EXPECT_GT(v_many[0], 0.0);
    EXPECT_GT(v_many[1], 0.0);
    EXPECT_DOUBLE_EQ(v_many[0], checked_e[0]);
    EXPECT_DOUBLE_EQ(v_many[1], checked_e[1]);
    EXPECT_EQ(calls, 6);
}

void hearModelUpdate(void* ctx, unsigned long long state)
{
    auto* heard = static_cast<std::pair<int, unsigned long long>*>(ctx);
    ++heard->first;
    heard->second = state;
}

TEST(GprEngineResidualPrior, RejectsANonFiniteResidual)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    std::string err;
    auto energy = pot::EnginePotential::open(
        path, makeResidualPriorConfig1d(makeResidualPriorHeader1d(), 0.0, -2.0),
        err);
    ASSERT_NE(energy, nullptr) << err;
    EXPECT_EQ(energy->hint(makeLearnHint1d({1.0e200}, {0.0}, {0.0}), err),
              RGPOT_ENGINE_ERR_INVALID);
    EXPECT_NE(err.find("residual energy is not finite"), std::string::npos)
        << err;
    RgpotEngineGprStats st{};
    ASSERT_EQ(energy->gprStats(st), RGPOT_ENGINE_OK);
    EXPECT_EQ(st.observations, 0u);
    EXPECT_EQ(energy->hint(makeLearnHint1d({0.2}, {-0.04}, {-0.4}), err),
              RGPOT_ENGINE_OK)
        << err;
    ASSERT_EQ(energy->gprStats(st), RGPOT_ENGINE_OK);
    EXPECT_EQ(st.observations, 1u);

    auto gradient = pot::EnginePotential::open(
        path,
        makeResidualPriorConfig1d(makeResidualPriorHeader1d(), 0.0, -1.0e308),
        err);
    ASSERT_NE(gradient, nullptr) << err;
    EXPECT_EQ(gradient->hint(makeLearnHint1d({1.0}, {0.0}, {1.0e308}), err),
              RGPOT_ENGINE_ERR_INVALID);
    EXPECT_NE(err.find("residual gradient is not finite"), std::string::npos)
        << err;
    ASSERT_EQ(gradient->gprStats(st), RGPOT_ENGINE_OK);
    EXPECT_EQ(st.observations, 0u);
}

TEST(GprEngineResidualPrior, TrainingWindowChangeRefitsThePosterior)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    const std::size_t d = 6;
    const std::vector<double> x_ts = {0.0, 0.0, 0.0, 1.2, 0.02, 0.0};
    std::vector<double> h_ts(d * d, 0.0);
    for (std::size_t i = 0; i < d; ++i) {
        h_ts[i * d + i] = static_cast<double>(i + 1);
    }
    const auto cfg = buildResidualConfig(2, x_ts, 0.0, h_ts, RGPOT_GPR_HILL_GP);
    const auto learn = [d](int from, int to) {
        RgpotEngineGprHint hint{};
        hint.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
        hint.version = RGPOT_ENGINE_GPR_HINT_VERSION;
        hint.kind = RGPOT_ENGINE_GPR_HINT_LEARN_POINTS;
        hint.n_points = to - from;
        hint.n_coords = static_cast<long>(d);
        std::vector<double> xs, es, gs;
        for (int i = from; i < to; ++i) {
            const std::vector<double> x = {0.0,           0.0,      0.0,
                                           1.0 + 0.1 * i, 0.04 * i, 0.0};
            double e = 0.0;
            std::vector<double> g;
            ljEnergyGradient(x.data(), e, g);
            xs.insert(xs.end(), x.begin(), x.end());
            es.push_back(e);
            gs.insert(gs.end(), g.begin(), g.end());
        }
        std::vector<unsigned char> m(sizeof(hint) +
                                     (xs.size() + es.size() + gs.size()) *
                                         sizeof(double));
        std::memcpy(m.data(), &hint, sizeof(hint));
        double* p = reinterpret_cast<double*>(m.data() + sizeof(hint));
        std::copy(xs.begin(), xs.end(), p);
        std::copy(es.begin(), es.end(), p + xs.size());
        std::copy(gs.begin(), gs.end(), p + xs.size() + es.size());
        return m;
    };
    const auto window = [](long n) {
        RgpotEngineGprHint hint{};
        hint.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
        hint.version = RGPOT_ENGINE_GPR_HINT_VERSION;
        hint.kind = RGPOT_ENGINE_GPR_HINT_SET_TRAINING;
        hint.n_points = n;
        hint.phase = 0;
        std::vector<unsigned char> m(sizeof(hint));
        std::memcpy(m.data(), &hint, sizeof(hint));
        return m;
    };
    const int z[2] = {1, 1};
    const std::vector<double> q = {0.0, 0.0, 0.0, 1.1, 0.04, 0.0};
    std::string err;
    auto eng = pot::EnginePotential::open(path, cfg, err);
    ASSERT_NE(eng, nullptr) << err;
    ASSERT_EQ(eng->hint(learn(0, 4), err), RGPOT_ENGINE_OK) << err;
    std::vector<double> full(d * d, 0.0);
    ASSERT_EQ(eng->hessianChecked(2, q.data(), d, z, full.data(), full.size(),
                                  nullptr),
              RGPOT_ENGINE_OK)
        << eng->lastError();
    EXPECT_EQ(eng->modelState(), 1u);
    ASSERT_EQ(eng->hint(window(2), err), RGPOT_ENGINE_OK) << err;
    EXPECT_EQ(eng->modelState(), 1u);
    std::vector<double> narrowed(d * d, 0.0);
    ASSERT_EQ(eng->hessianChecked(2, q.data(), d, z, narrowed.data(),
                                  narrowed.size(), nullptr),
              RGPOT_ENGINE_OK)
        << eng->lastError();
    EXPECT_EQ(eng->modelState(), 2u);
    EXPECT_NE(narrowed, full);
    RgpotEngineGprStats st{};
    ASSERT_EQ(eng->gprStats(st), RGPOT_ENGINE_OK);
    EXPECT_EQ(st.fits, 2u);

    auto cold = pot::EnginePotential::open(path, cfg, err);
    ASSERT_NE(cold, nullptr) << err;
    ASSERT_EQ(cold->hint(window(2), err), RGPOT_ENGINE_OK) << err;
    ASSERT_EQ(cold->hint(learn(0, 4), err), RGPOT_ENGINE_OK) << err;
    std::vector<double> recent(d * d, 0.0);
    ASSERT_EQ(cold->hessianChecked(2, q.data(), d, z, recent.data(),
                                   recent.size(), nullptr),
              RGPOT_ENGINE_OK)
        << cold->lastError();
    for (std::size_t k = 0; k < d * d; ++k) {
#ifdef GPR_LINALG_CUSOLVER
        constexpr double kEpsScale = 128.0;
#else
        constexpr double kEpsScale = 16.0;
#endif
        const double tol = kEpsScale * std::numeric_limits<double>::epsilon() *
                           (1.0 + std::abs(recent[k]));
        EXPECT_NEAR(narrowed[k], recent[k], tol) << k;
    }
}

TEST(GprEngineResidualPrior, ResidualFitFiresOnModelUpdate)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    std::string err;
    auto eng = pot::EnginePotential::open(
        path, makeResidualPriorConfig1d(makeResidualPriorHeader1d(), 0.0, -2.0),
        err);
    ASSERT_NE(eng, nullptr) << err;
    const std::vector<double> xs = {-0.2, 0.0, 0.2};
    const std::vector<double> es = {-0.04, 0.0, -0.04};
    const std::vector<double> gs = {0.4, 0.0, -0.4};
    ASSERT_EQ(eng->hint(makeLearnHint1d(xs, es, gs), err), RGPOT_ENGINE_OK)
        << err;
    std::pair<int, unsigned long long> heard{0, 0};
    RgpotEngineCallbacks cb{};
    cb.ctx = &heard;
    cb.oracle = ljOracle;
    cb.on_model_update = hearModelUpdate;
    ASSERT_EQ(eng->setCallbacks(cb), RGPOT_ENGINE_OK);
    const int z[5] = {1, 1, 1, 1, 1};
    const double q = 0.05;
    double h = 0.0;
    ASSERT_EQ(eng->hessianChecked(5, &q, 1, z, &h, 1, nullptr), RGPOT_ENGINE_OK)
        << eng->lastError();
    EXPECT_EQ(heard.first, 1);
    EXPECT_EQ(heard.second, 1u);
    ASSERT_EQ(eng->hint(makeLearnHint1d({0.4}, {-0.1}, {-0.5}), err),
              RGPOT_ENGINE_OK)
        << err;
    ASSERT_EQ(eng->hessianChecked(5, &q, 1, z, &h, 1, nullptr), RGPOT_ENGINE_OK)
        << eng->lastError();
    EXPECT_EQ(heard.first, 2);
    EXPECT_EQ(heard.second, 2u);
}

TEST(GprEngineResidualPrior, WrapCarriesSurrogateVarianceAndExactOracleZeros)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    const std::size_t d = 6;
    const std::vector<double> x_ts = {0.0, 0.0, 0.0, 1.2, 0.02, 0.0};
    std::vector<double> h_ts(d * d, 0.0);
    for (std::size_t i = 0; i < d; ++i) {
        h_ts[i * d + i] = static_cast<double>(i + 1);
    }
    std::string err;
    std::shared_ptr<pot::EnginePotential> eng = pot::EnginePotential::open(
        path, buildResidualConfig(2, x_ts, 0.0, h_ts, RGPOT_GPR_HILL_GP), err);
    ASSERT_NE(eng, nullptr) << err;
    int calls = 0;
    RgpotEngineCallbacks cb{};
    cb.ctx = &calls;
    cb.oracle = ljOracle;
    ASSERT_EQ(eng->setCallbacks(cb), RGPOT_ENGINE_OK);
    auto wrapper = pot::EnginePotential::wrap(eng);
    const int z[2] = {1, 1};
    for (int i = 0; i < 4; ++i) {
        const double bond = 1.0 + 0.15 * static_cast<double>(i);
        const double lat = 0.05 * static_cast<double>(i);
        const double x[6] = {0.0, 0.0, 0.0, bond, lat, 0.0};
        double f[6] = {};
        double e = 0.0;
        double energy_noise = -1.0;
        double force_noise = -1.0;
        wrapper.forceWithUncertainty(2, x, z, f, &e, &energy_noise,
                                     &force_noise, nullptr);
        EXPECT_DOUBLE_EQ(energy_noise, 0.0);
        EXPECT_DOUBLE_EQ(force_noise, 0.0);
    }
    EXPECT_EQ(calls, 4);

    const auto phase = phaseHint(RGPOT_GPR_PHASE_SURROGATE);
    ASSERT_EQ(eng->hint(phase, err), RGPOT_ENGINE_OK) << err;
    const double query[6] = {0.0, 0.0, 0.0, 1.7, 0.25, 0.0};
    double f_surr[6] = {};
    double e_surr = 0.0;
    double energy_noise = -1.0;
    double force_noise = -1.0;
    wrapper.forceWithUncertainty(2, query, z, f_surr, &e_surr, &energy_noise,
                                 &force_noise, nullptr);
    EXPECT_DOUBLE_EQ(energy_noise, 0.0);
    EXPECT_GT(force_noise, 0.0);
    EXPECT_TRUE(std::isfinite(force_noise));
    double slot = -1.0;
    double f_slot[6] = {};
    double e_slot = 0.0;
    ASSERT_EQ(eng->force(2, query, z, nullptr, f_slot, &e_slot, &slot),
              RGPOT_ENGINE_OK)
        << eng->lastError();
    EXPECT_DOUBLE_EQ(force_noise, slot);

    const double queries[12] = {0.0, 0.0, 0.0, 1.65, 0.22, 0.0,
                                0.0, 0.0, 0.0, 0.95, -0.2, 0.0};
    const double box[9] = {};
    double f_many[12] = {};
    double e_many[2] = {};
    double v_many[2] = {-1.0, -1.0};
    wrapper.forceBatch(2, 2, queries, z, f_many, e_many, v_many, box);
    EXPECT_GT(v_many[0], 0.0);
    EXPECT_GT(v_many[1], 0.0);
    double slot_batch[2] = {-1.0, -1.0};
    double f_batch[12] = {};
    double e_batch[2] = {};
    ASSERT_EQ(eng->forceBatch(2, 2, queries, z, nullptr, f_batch, e_batch,
                              slot_batch),
              RGPOT_ENGINE_OK)
        << eng->lastError();
    EXPECT_DOUBLE_EQ(v_many[0], slot_batch[0]);
    EXPECT_DOUBLE_EQ(v_many[1], slot_batch[1]);
    EXPECT_EQ(calls, 4);
}

}  // namespace

TEST(GprEngineResidualPrior, BatchNullForcesDoesNotLearnOrCountGradients)
{
    const std::string path = enginePath();
    ASSERT_FALSE(path.empty())
        << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    const std::size_t d = 6;
    const std::vector<double> x_ts = {0.0, 0.0, 0.0, 1.2, 0.02, 0.0};
    std::vector<double> h_ts(d * d, 0.0);
    for (std::size_t i = 0; i < d; ++i) {
        h_ts[i * d + i] = static_cast<double>(i + 1);
    }
    const int z[2] = {1, 1};
    const double queries[12] = {0.0, 0.0, 0.0, 1.10, 0.02, 0.0,
                                0.0, 0.0, 0.0, 1.40, 0.06, 0.0};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    const auto open = [&](std::string& err) {
        return pot::EnginePotential::open(
            path, buildResidualConfig(2, x_ts, 0.0, h_ts, RGPOT_GPR_HILL_GP),
            err);
    };

    std::string err;
    std::shared_ptr<pot::EnginePotential> eng = open(err);
    ASSERT_NE(eng, nullptr) << err;
    int calls = 0;
    RgpotEngineCallbacks cb{};
    cb.ctx = &calls;
    cb.oracle = ljOracle;
    ASSERT_EQ(eng->setCallbacks(cb), RGPOT_ENGINE_OK);
    auto wrapper = pot::EnginePotential::wrap(eng);
    ASSERT_TRUE(wrapper.hasForceBatch());

    double energies[2] = {-99.0, -99.0};
    double force_noise[2] = {-3.0, -3.0};
    EXPECT_NO_THROW(wrapper.forceBatch(2, 2, queries, z, nullptr, energies,
                                       force_noise, nullptr));
    EXPECT_EQ(calls, 2);
    double e0 = 0.0;
    double e1 = 0.0;
    std::vector<double> gradient;
    ljEnergyGradient(queries, e0, gradient);
    ljEnergyGradient(queries + 6, e1, gradient);
    EXPECT_DOUBLE_EQ(energies[0], e0);
    EXPECT_DOUBLE_EQ(energies[1], e1);
    EXPECT_DOUBLE_EQ(force_noise[0], 0.0);
    EXPECT_DOUBLE_EQ(force_noise[1], 0.0);
    RgpotEngineGprStats stats{};
    ASSERT_EQ(eng->gprStats(stats), RGPOT_ENGINE_OK);
    EXPECT_EQ(stats.observations, 0u);
    EXPECT_EQ(stats.true_gradient_calls, 0u);
    EXPECT_EQ(stats.true_energy_calls, 2u);

    double forces[12] = {};
    double learned[2] = {};
    wrapper.forceBatch(2, 2, queries, z, forces, learned, nullptr, nullptr);
    ASSERT_EQ(eng->gprStats(stats), RGPOT_ENGINE_OK);
    EXPECT_EQ(stats.observations, 2u);
    EXPECT_EQ(stats.true_gradient_calls, 2u);
    EXPECT_EQ(stats.true_energy_calls, 4u);

    err.clear();
    eng = open(err);
    ASSERT_NE(eng, nullptr) << err;
    calls = 0;
    cb.ctx = &calls;
    ASSERT_EQ(eng->setCallbacks(cb), RGPOT_ENGINE_OK);
    wrapper = pot::EnginePotential::wrap(eng);
    for (double& value: forces)
        value = -17.0;
    try {
        wrapper.forceBatch(2, 2, queries, z, forces, nullptr, nullptr, box);
        FAIL() << "null batch energies must be an error";
    } catch (const pot::EngineError& error) {
        EXPECT_EQ(error.status(), -1);
    }
    EXPECT_EQ(calls, 0);
    for (const double value: forces)
        EXPECT_DOUBLE_EQ(value, -17.0);
    ASSERT_EQ(eng->gprStats(stats), RGPOT_ENGINE_OK);
    EXPECT_EQ(stats.observations, 0u);
    EXPECT_EQ(stats.true_gradient_calls, 0u);
    EXPECT_EQ(stats.true_energy_calls, 0u);
}

TEST(GprEngineResidualPrior, HillPhaseFollowsTheHillPolicy)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }

    // RGPOT_GPR_HILL_GP: Hill oracle points join the posterior, which
    // answers the Hill curvature.
    const HillOutcome gp = runHillPhase(path, RGPOT_GPR_HILL_GP);
    EXPECT_EQ(gp.oracle_calls, 7);
    EXPECT_EQ(gp.true_energy_calls, 7u);
    EXPECT_EQ(gp.observations_entering, 4u);
    EXPECT_EQ(gp.observations_after, 7u);
    EXPECT_EQ(gp.orbit_hessian_rc, RGPOT_ENGINE_OK);
    EXPECT_EQ(gp.hill_hessian_rc, RGPOT_ENGINE_OK) << gp.hill_error;
    EXPECT_EQ(gp.hill_action_rc, RGPOT_ENGINE_OK);

    // RGPOT_GPR_HILL_TRUE: the oracle still answers every Hill point, the
    // posterior keeps its entering observations, and Hill curvature is
    // refused so the host takes it from the oracle. Orbit curvature is
    // unaffected.
    const HillOutcome tr = runHillPhase(path, RGPOT_GPR_HILL_TRUE);
    EXPECT_EQ(tr.oracle_calls, 7);
    EXPECT_EQ(tr.true_energy_calls, 7u);
    EXPECT_EQ(tr.observations_entering, 4u);
    EXPECT_EQ(tr.observations_after, 4u);
    EXPECT_EQ(tr.orbit_hessian_rc, RGPOT_ENGINE_OK);
    EXPECT_EQ(tr.hill_hessian_rc, RGPOT_ENGINE_ERR_UNSUPPORTED);
    EXPECT_NE(tr.hill_error.find("RGPOT_GPR_HILL_TRUE"), std::string::npos)
        << tr.hill_error;
    EXPECT_EQ(tr.hill_action_rc, RGPOT_ENGINE_ERR_UNSUPPORTED);
}

TEST(GprEngineResidualPrior, RejectsLearnPointsWhosePayloadSizeOverflows)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    std::string err;
    auto eng = pot::EnginePotential::open(
        path, makeResidualPriorConfig1d(makeResidualPriorHeader1d(), 0.0, -2.0),
        err);
    ASSERT_NE(eng, nullptr) << err;
    // With d = 1 the payload is 3 n doubles. n = floor(2^61 / 3) + 1 makes
    // 3 n = 2^61 + 1, whose byte count wraps to 8 modulo 2^64, so an
    // unchecked size equals a header plus one double.
    RgpotEngineGprHint hint{};
    hint.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
    hint.version = RGPOT_ENGINE_GPR_HINT_VERSION;
    hint.kind = RGPOT_ENGINE_GPR_HINT_LEARN_POINTS;
    hint.n_points = static_cast<long>((std::size_t{1} << 61) / 3 + 1);
    hint.n_coords = 1;
    std::vector<unsigned char> msg(sizeof(hint) + sizeof(double));
    std::memcpy(msg.data(), &hint, sizeof(hint));
    EXPECT_EQ(eng->hint(msg, err), RGPOT_ENGINE_ERR_INVALID);
    EXPECT_NE(err.find("overflows"), std::string::npos) << err;
    RgpotEngineGprStats st{};
    ASSERT_EQ(eng->gprStats(st), RGPOT_ENGINE_OK);
    EXPECT_EQ(st.observations, 0u);
}

TEST(GprEngineResidualPrior,
     SetTrainingWindowsFitsAndAppendsAtFixedHyperparameters)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    const std::size_t d = 6;
    const std::vector<double> x_ts = {0.0, 0.0, 0.0, 1.2, 0.02, 0.0};
    std::vector<double> h_ts(d * d, 0.0);
    for (std::size_t i = 0; i < d; ++i) {
        h_ts[i * d + i] = static_cast<double>(i + 1);
    }
    const auto cfg = buildResidualConfig(2, x_ts, 0.0, h_ts, RGPOT_GPR_HILL_GP);
    const auto learn = [d](int from, int to) {
        RgpotEngineGprHint hint{};
        hint.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
        hint.version = RGPOT_ENGINE_GPR_HINT_VERSION;
        hint.kind = RGPOT_ENGINE_GPR_HINT_LEARN_POINTS;
        hint.n_points = to - from;
        hint.n_coords = static_cast<long>(d);
        std::vector<double> xs, es, gs;
        for (int i = from; i < to; ++i) {
            const std::vector<double> x = {0.0,           0.0,      0.0,
                                           1.0 + 0.1 * i, 0.04 * i, 0.0};
            double e = 0.0;
            std::vector<double> g;
            ljEnergyGradient(x.data(), e, g);
            xs.insert(xs.end(), x.begin(), x.end());
            es.push_back(e);
            gs.insert(gs.end(), g.begin(), g.end());
        }
        std::vector<unsigned char> m(sizeof(hint) +
                                     (xs.size() + es.size() + gs.size()) *
                                         sizeof(double));
        std::memcpy(m.data(), &hint, sizeof(hint));
        double* p = reinterpret_cast<double*>(m.data() + sizeof(hint));
        std::copy(xs.begin(), xs.end(), p);
        std::copy(es.begin(), es.end(), p + xs.size());
        std::copy(gs.begin(), gs.end(), p + xs.size() + es.size());
        return m;
    };
    const auto training = [](long window, int fixed) {
        RgpotEngineGprHint hint{};
        hint.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
        hint.version = RGPOT_ENGINE_GPR_HINT_VERSION;
        hint.kind = RGPOT_ENGINE_GPR_HINT_SET_TRAINING;
        hint.n_points = window;
        hint.phase = fixed;
        std::vector<unsigned char> m(sizeof(hint));
        std::memcpy(m.data(), &hint, sizeof(hint));
        return m;
    };
    const int z[2] = {1, 1};
    std::string err;

    auto rejecting = pot::EnginePotential::open(path, cfg, err);
    ASSERT_NE(rejecting, nullptr) << err;
    EXPECT_EQ(rejecting->hint(training(-1, 0), err), RGPOT_ENGINE_ERR_INVALID);
    EXPECT_EQ(rejecting->hint(training(0, 2), err), RGPOT_ENGINE_ERR_INVALID);

    auto fixed = pot::EnginePotential::open(path, cfg, err);
    ASSERT_NE(fixed, nullptr) << err;
    ASSERT_EQ(fixed->hint(training(0, 1), err), RGPOT_ENGINE_OK) << err;
    ASSERT_EQ(fixed->hint(learn(0, 4), err), RGPOT_ENGINE_OK) << err;
    std::vector<double> hess(d * d, 0.0);
    ASSERT_EQ(fixed->hessianChecked(2, x_ts.data(), d, z, hess.data(),
                                    hess.size(), nullptr),
              RGPOT_ENGINE_OK)
        << fixed->lastError();
    ASSERT_EQ(fixed->hint(learn(4, 6), err), RGPOT_ENGINE_OK) << err;
    ASSERT_EQ(fixed->hessianChecked(2, x_ts.data(), d, z, hess.data(),
                                    hess.size(), nullptr),
              RGPOT_ENGINE_OK)
        << fixed->lastError();
    RgpotEngineGprStats st{};
    ASSERT_EQ(fixed->gprStats(st), RGPOT_ENGINE_OK);
    EXPECT_EQ(st.fits, 1u);
    EXPECT_EQ(st.fixed_appends, 1u);
    EXPECT_EQ(st.observations, 6u);

    // A window of two trains on the two most recent rows only.
    const std::vector<double> q = {0.0, 0.0, 0.0, 1.1, 0.04, 0.0};
    const auto hessian_after = [&](const std::vector<unsigned char>* setup,
                                   int from, int to) {
        std::vector<double> h(d * d, 0.0);
        auto eng = pot::EnginePotential::open(path, cfg, err);
        EXPECT_NE(eng, nullptr) << err;
        if (!eng) return h;
        if (setup != nullptr) {
            EXPECT_EQ(eng->hint(*setup, err), RGPOT_ENGINE_OK) << err;
        }
        EXPECT_EQ(eng->hint(learn(from, to), err), RGPOT_ENGINE_OK) << err;
        EXPECT_EQ(
            eng->hessianChecked(2, q.data(), d, z, h.data(), h.size(), nullptr),
            RGPOT_ENGINE_OK)
            << eng->lastError();
        return h;
    };
    const auto window2 = training(2, 0);
    const auto windowed = hessian_after(&window2, 0, 4);
    const auto recent = hessian_after(nullptr, 2, 4);
    const auto all = hessian_after(nullptr, 0, 4);
    for (std::size_t k = 0; k < d * d; ++k) {
        EXPECT_DOUBLE_EQ(windowed[k], recent[k]) << k;
    }
    EXPECT_NE(windowed, all);
}

namespace {

struct FixedWindowPosterior {
    double energy = 0.0;
    double variance = 0.0;
    std::vector<double> force;
    unsigned long long fits = 0;
    unsigned long long fixed_appends = 0;
    bool ok = false;
};

std::vector<unsigned char> dimerLearnHint(int from, int to)
{
    constexpr std::size_t d = 6;
    RgpotEngineGprHint hint{};
    hint.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
    hint.version = RGPOT_ENGINE_GPR_HINT_VERSION;
    hint.kind = RGPOT_ENGINE_GPR_HINT_LEARN_POINTS;
    hint.n_points = to - from;
    hint.n_coords = static_cast<long>(d);
    std::vector<double> xs;
    std::vector<double> es;
    std::vector<double> gs;
    for (int i = from; i < to; ++i) {
        const std::vector<double> x = {0.0,           0.0,      0.0,
                                       1.0 + 0.1 * i, 0.04 * i, 0.0};
        double e = 0.0;
        std::vector<double> g;
        ljEnergyGradient(x.data(), e, g);
        xs.insert(xs.end(), x.begin(), x.end());
        es.push_back(e);
        gs.insert(gs.end(), g.begin(), g.end());
    }
    std::vector<unsigned char> m(
        sizeof(hint) + (xs.size() + es.size() + gs.size()) * sizeof(double));
    std::memcpy(m.data(), &hint, sizeof(hint));
    double* p = reinterpret_cast<double*>(m.data() + sizeof(hint));
    std::copy(xs.begin(), xs.end(), p);
    std::copy(es.begin(), es.end(), p + xs.size());
    std::copy(gs.begin(), gs.end(), p + xs.size() + es.size());
    return m;
}

std::vector<unsigned char> trainingHint(long window, int fixed)
{
    RgpotEngineGprHint hint{};
    hint.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
    hint.version = RGPOT_ENGINE_GPR_HINT_VERSION;
    hint.kind = RGPOT_ENGINE_GPR_HINT_SET_TRAINING;
    hint.n_points = window;
    hint.phase = fixed;
    std::vector<unsigned char> m(sizeof(hint));
    std::memcpy(m.data(), &hint, sizeof(hint));
    return m;
}

std::vector<unsigned char> incorporateHint()
{
    RgpotEngineGprHint hint{};
    hint.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
    hint.version = RGPOT_ENGINE_GPR_HINT_VERSION;
    hint.kind = RGPOT_ENGINE_GPR_HINT_INCORPORATE;
    std::vector<unsigned char> m(sizeof(hint));
    std::memcpy(m.data(), &hint, sizeof(hint));
    return m;
}

std::vector<unsigned char> dimerResidualConfig()
{
    constexpr std::size_t d = 6;
    const std::vector<double> x_ts = {0.0, 0.0, 0.0, 1.2, 0.02, 0.0};
    std::vector<double> h_ts(d * d, 0.0);
    for (std::size_t i = 0; i < d; ++i) {
        h_ts[i * d + i] = static_cast<double>(i + 1);
    }
    return buildResidualConfig(2, x_ts, 0.0, h_ts, RGPOT_GPR_HILL_GP);
}

FixedWindowPosterior posteriorAfterFixedSteps(
    const std::string& path, const std::vector<unsigned char>& cfg,
    const std::vector<std::vector<unsigned char>>& steps)
{
    FixedWindowPosterior out;
    constexpr std::size_t d = 6;
    const double query[6] = {0.0, 0.0, 0.0, 1.7, 0.25, 0.0};
    const int z[2] = {1, 1};
    std::string err;
    auto eng = pot::EnginePotential::open(path, cfg, err);
    if (!eng) {
        ADD_FAILURE() << err;
        return out;
    }
    for (const auto& step: steps) {
        if (eng->hint(step, err) != RGPOT_ENGINE_OK) {
            ADD_FAILURE() << err;
            return out;
        }
    }
    RgpotEngineGprStats st{};
    if (eng->gprStats(st) != RGPOT_ENGINE_OK) {
        ADD_FAILURE() << "gpr stats";
        return out;
    }
    out.fits = st.fits;
    out.fixed_appends = st.fixed_appends;
    if (eng->hint(phaseHint(RGPOT_GPR_PHASE_SURROGATE), err) !=
        RGPOT_ENGINE_OK) {
        ADD_FAILURE() << err;
        return out;
    }
    out.force.assign(d, 0.0);
    if (eng->force(2, query, z, nullptr, out.force.data(), &out.energy,
                   &out.variance) != RGPOT_ENGINE_OK) {
        ADD_FAILURE() << eng->lastError();
        return out;
    }
    out.ok = true;
    return out;
}

void expectPosteriorMatches(const FixedWindowPosterior& got,
                            const FixedWindowPosterior& fresh)
{
    ASSERT_TRUE(got.ok);
    ASSERT_TRUE(fresh.ok);
    const auto near = [](double got_value, double fresh_value) {
        const double tol = 16.0 * std::numeric_limits<double>::epsilon() *
                           (1.0 + std::abs(fresh_value));
        EXPECT_NEAR(got_value, fresh_value, tol);
    };
    near(got.energy, fresh.energy);
    near(got.variance, fresh.variance);
    ASSERT_EQ(got.force.size(), fresh.force.size());
    for (std::size_t i = 0; i < got.force.size(); ++i) {
        near(got.force[i], fresh.force[i]);
    }
}

}  // namespace

// SET_TRAINING window 2 phase 1, learn 4, fit, learn 2, then window 0 phase 1
// and fit. The first factor holds only the last two of those four rows.
// Opening the window with new rows pending must train every stored row, the
// same posterior as one fresh fit on all six.
TEST(GprEngineResidualPrior, OpeningAWindowedFixedFactorRetrainsEveryRow)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    const auto cfg = dimerResidualConfig();
    const auto walked = posteriorAfterFixedSteps(
        path, cfg,
        {trainingHint(2, 1), dimerLearnHint(0, 4), incorporateHint(),
         dimerLearnHint(4, 6), trainingHint(0, 1), incorporateHint()});
    const auto fresh = posteriorAfterFixedSteps(
        path, cfg,
        {trainingHint(0, 1), dimerLearnHint(0, 6), incorporateHint()});
    ASSERT_TRUE(walked.ok);
    ASSERT_TRUE(fresh.ok);
    EXPECT_EQ(walked.fits, 2u);
    EXPECT_EQ(walked.fixed_appends, 0u);
    EXPECT_EQ(fresh.fits, 1u);
    EXPECT_EQ(fresh.fixed_appends, 0u);
    expectPosteriorMatches(walked, fresh);
}

// A shrink (or any other non-zero window) full-retrains that suffix. Returning
// to a zero window with new rows pending used to append those rows onto the
// suffix and leave the omitted prefix out of the factor.
TEST(GprEngineResidualPrior, ShrinkingThenOpeningRetrainsTheOmittedPrefix)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    const auto cfg = dimerResidualConfig();
    const auto walked = posteriorAfterFixedSteps(
        path, cfg,
        {trainingHint(4, 1), dimerLearnHint(0, 6), incorporateHint(),
         trainingHint(2, 1), incorporateHint(), dimerLearnHint(6, 8),
         trainingHint(0, 1), incorporateHint()});
    const auto fresh = posteriorAfterFixedSteps(
        path, cfg,
        {trainingHint(0, 1), dimerLearnHint(0, 8), incorporateHint()});
    ASSERT_TRUE(walked.ok);
    ASSERT_TRUE(fresh.ok);
    EXPECT_EQ(walked.fits, 3u);
    EXPECT_EQ(walked.fixed_appends, 0u);
    expectPosteriorMatches(walked, fresh);
}

// Changing one positive window for another already refits that window. The
// posterior is the fresh fit on the new suffix, with no fixed append.
TEST(GprEngineResidualPrior, ChangingANonzeroWindowRefitsThatWindow)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    const auto cfg = dimerResidualConfig();
    const auto walked = posteriorAfterFixedSteps(
        path, cfg,
        {trainingHint(4, 1), dimerLearnHint(0, 8), incorporateHint(),
         trainingHint(3, 1), incorporateHint()});
    const auto fresh = posteriorAfterFixedSteps(
        path, cfg,
        {trainingHint(3, 1), dimerLearnHint(0, 8), incorporateHint()});
    ASSERT_TRUE(walked.ok);
    ASSERT_TRUE(fresh.ok);
    EXPECT_EQ(walked.fits, 2u);
    EXPECT_EQ(walked.fixed_appends, 0u);
    EXPECT_EQ(fresh.fixed_appends, 0u);
    expectPosteriorMatches(walked, fresh);
}

// 6 * 3074457345618258603 = 2^64 + 2, so the product wraps to 2 on 64-bit
// size_t. The buffers below are long enough for that wrapped product and the
// energy length claims the original count, which is how the unchecked
// comparisons used to pass.
constexpr long kOverflowSystems = 3074457345618258603L;

struct OverflowEngine {
    void* handle = nullptr;
    RgpotEnginePot* pot = nullptr;
    using hint_fn = int (*)(RgpotEnginePot*, const void*, std::size_t, char*,
                            std::size_t);
    using batch_fn = int (*)(RgpotEnginePot*, long, long, const double*,
                             const int*, double*, double*, double*,
                             const double*, rgpot_engine_coord_transform,
                             void*);
    using var_fn = int (*)(RgpotEnginePot*, long, long, const double*,
                           std::size_t, const int*, double*, std::size_t,
                           double*, std::size_t, const double*);
    using destroy_fn = void (*)(RgpotEnginePot*);
    hint_fn hint = nullptr;
    batch_fn batch = nullptr;
    var_fn variance = nullptr;
    destroy_fn destroy = nullptr;

    ~OverflowEngine()
    {
        if (pot != nullptr && destroy != nullptr) destroy(pot);
        if (handle != nullptr) dlclose(handle);
    }

    bool open(std::string& err)
    {
        const std::string path = enginePath();
        if (path.empty()) return false;
        handle = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (handle == nullptr) {
            err = dlerror();
            return false;
        }
        using create_fn =
            RgpotEnginePot* (*)(const void*, std::size_t, char*, std::size_t);
        auto create =
            reinterpret_cast<create_fn>(dlsym(handle, "rgpot_engine_create"));
        destroy =
            reinterpret_cast<destroy_fn>(dlsym(handle, "rgpot_engine_destroy"));
        hint = reinterpret_cast<hint_fn>(dlsym(handle, "rgpot_engine_hint"));
        batch = reinterpret_cast<batch_fn>(
            dlsym(handle, "rgpot_engine_force_batch"));
        variance = reinterpret_cast<var_fn>(
            dlsym(handle, "rgpot_engine_predict_variance_checked"));
        if (create == nullptr || destroy == nullptr || hint == nullptr ||
            batch == nullptr || variance == nullptr) {
            err = "engine export missing";
            return false;
        }
        const std::size_t d = 6;
        const std::vector<double> x_ts = {0.0, 0.0, 0.0, 1.2, 0.02, 0.0};
        std::vector<double> h_ts(d * d, 0.0);
        for (std::size_t i = 0; i < d; ++i)
            h_ts[i * d + i] = static_cast<double>(i + 1);
        const auto cfg =
            buildResidualConfig(2, x_ts, 0.0, h_ts, RGPOT_GPR_HILL_GP);
        char buf[256] = {0};
        pot = create(cfg.data(), cfg.size(), buf, sizeof buf);
        if (pot == nullptr) {
            err = buf;
            return false;
        }
        return true;
    }
};

TEST(GprEngineResidualPrior, RejectsOverflowingForceBatch)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    std::string err;
    OverflowEngine eng;
    ASSERT_TRUE(eng.open(err)) << err;
    RgpotEngineGprHint phase{};
    phase.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
    phase.version = RGPOT_ENGINE_GPR_HINT_VERSION;
    phase.kind = RGPOT_ENGINE_GPR_HINT_SET_PHASE;
    phase.phase = RGPOT_GPR_PHASE_SURROGATE;
    char buf[256] = {0};
    ASSERT_EQ(eng.hint(eng.pot, &phase, sizeof phase, buf, sizeof buf),
              RGPOT_ENGINE_OK)
        << buf;
    const double positions[6] = {0.0, 0.0, 0.0, 1.2, 0.02, 0.0};
    const int z[2] = {1, 1};
    double energy = 0.0;
    double force = 0.0;
    EXPECT_EQ(eng.batch(eng.pot, kOverflowSystems, 2, positions, z, &force,
                        &energy, nullptr, nullptr, nullptr, nullptr),
              RGPOT_ENGINE_ERR_INVALID);
}

TEST(GprEngineResidualPrior, RejectsOverflowingVarianceBatch)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    std::string err;
    OverflowEngine eng;
    ASSERT_TRUE(eng.open(err)) << err;
    const std::size_t d = 6;
    const std::vector<double> x = {0.0, 0.0, 0.0, 1.2, 0.02, 0.0};
    double e = 0.0;
    std::vector<double> g;
    ljEnergyGradient(x.data(), e, g);
    RgpotEngineGprHint learn{};
    learn.magic = RGPOT_ENGINE_GPR_HINT_MAGIC;
    learn.version = RGPOT_ENGINE_GPR_HINT_VERSION;
    learn.kind = RGPOT_ENGINE_GPR_HINT_LEARN_POINTS;
    learn.n_points = 1;
    learn.n_coords = static_cast<long>(d);
    std::vector<unsigned char> msg(sizeof(learn) +
                                   (x.size() + 1 + g.size()) * sizeof(double));
    std::memcpy(msg.data(), &learn, sizeof learn);
    auto* payload = reinterpret_cast<double*>(msg.data() + sizeof learn);
    std::copy(x.begin(), x.end(), payload);
    payload[x.size()] = e;
    std::copy(g.begin(), g.end(), payload + x.size() + 1);
    char buf[256] = {0};
    ASSERT_EQ(eng.hint(eng.pot, msg.data(), msg.size(), buf, sizeof buf),
              RGPOT_ENGINE_OK)
        << buf;
    const int z[2] = {1, 1};
    double var_e = 0.0;
    double var_g = 0.0;
    EXPECT_EQ(eng.variance(eng.pot, kOverflowSystems, 2, x.data(), x.size(), z,
                           &var_e, static_cast<std::size_t>(kOverflowSystems),
                           &var_g, x.size(), nullptr),
              RGPOT_ENGINE_ERR_INVALID);
}

namespace {

struct ScriptedOracle {
    double energy = 0.0;
    double force = 0.0;
    int calls = 0;
};

int scriptedOracle(void* ctx, long, const double*, const int*, double* forces,
                   double* energy, const double*)
{
    auto* script = static_cast<ScriptedOracle*>(ctx);
    ++script->calls;
    if (energy != nullptr) *energy = script->energy;
    if (forces != nullptr) *forces = script->force;
    return 0;
}

struct CartWalk {
    std::size_t cart = 0;
    int transforms = 0;
    int oracles = 0;
    double transform_sum[2] = {};
    double seen_coord[2] = {};
    bool padding_zero = true;
    bool saw_marker = true;
    std::ptrdiff_t transform_stride = -1;
    std::ptrdiff_t position_stride = -1;
    std::ptrdiff_t force_stride = -1;
    double* transform_pos0 = nullptr;
    const double* oracle_pos0 = nullptr;
    double* oracle_force0 = nullptr;
    double marker = 3.0;
};

int cartTransform(void* user, long nAtoms, double* positions, double*)
{
    auto* walk = static_cast<CartWalk*>(user);
    const auto cart = static_cast<std::size_t>(nAtoms) * 3;
    walk->cart = cart;
    double sum = 0.0;
    for (std::size_t i = 0; i < cart; ++i) {
        sum += positions[i];
        if (i != 0 && positions[i] != 0.0) walk->padding_zero = false;
    }
    if (walk->transforms < 2) walk->transform_sum[walk->transforms] = sum;
    if (walk->transforms == 0) walk->transform_pos0 = positions;
    if (walk->transforms == 1 && walk->transform_pos0 != nullptr) {
        walk->transform_stride = positions - walk->transform_pos0;
    }
    positions[cart - 1] = walk->marker;
    ++walk->transforms;
    return 0;
}

int cartOracle(void* ctx, long nAtoms, const double* positions, const int*,
               double* forces, double* energy, const double*)
{
    auto* walk = static_cast<CartWalk*>(ctx);
    const auto cart = static_cast<std::size_t>(nAtoms) * 3;
    const int call = walk->oracles;
    if (call < 2) {
        walk->seen_coord[call] = positions[0];
        // The transform leaves a marker in the last slot. Everything
        // between the packed coordinate and that slot stays the padding.
        for (std::size_t i = 1; i + 1 < cart; ++i) {
            if (positions[i] != 0.0) walk->padding_zero = false;
        }
        if (positions[cart - 1] != walk->marker) walk->saw_marker = false;
    }
    if (call == 0) {
        walk->oracle_pos0 = positions;
        walk->oracle_force0 = forces;
    }
    if (call == 1 && walk->oracle_pos0 != nullptr) {
        walk->position_stride = positions - walk->oracle_pos0;
    }
    if (call == 1 && walk->oracle_force0 != nullptr && forces != nullptr) {
        walk->force_stride = forces - walk->oracle_force0;
    }
    if (forces != nullptr) {
        for (std::size_t i = 0; i < cart; ++i) {
            forces[i] =
                1.25 + static_cast<double>(call) + static_cast<double>(i);
        }
    }
    if (energy != nullptr) *energy = 0.05;
    ++walk->oracles;
    return 0;
}

}  // namespace

TEST(GprEngineResidualPrior, RejectsNonFiniteOracleSamples)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    struct Case {
        const char* name;
        bool hill;
        bool batch;
        bool null_forces;
        double energy;
        double force;
        const char* message;
    };
    const Case cases[] = {
        {"hill energy", true, false, false, nan, 1.0,
         "gpr engine: oracle energy is not finite"},
        {"hill energy null forces", true, false, true, nan, 1.0,
         "gpr engine: oracle energy is not finite"},
        {"hill force", true, false, false, 0.2, nan,
         "gpr engine: oracle force is not finite"},
        {"hill batch energy", true, true, false, inf, 1.0,
         "gpr engine: oracle energy is not finite"},
        {"hill batch null forces", true, true, true, nan, 1.0,
         "gpr engine: oracle energy is not finite"},
        {"hill batch force", true, true, false, 0.2, inf,
         "gpr engine: oracle force is not finite"},
        {"saddle energy", false, false, false, inf, 1.0,
         "gpr engine: oracle energy is not finite"},
        {"saddle null forces", false, false, true, inf, 1.0,
         "gpr engine: oracle energy is not finite"},
        {"saddle force", false, false, false, 1.0, nan,
         "gpr engine: oracle force is not finite"},
        {"saddle batch energy", false, true, false, nan, -0.4,
         "gpr engine: oracle energy is not finite"},
        {"saddle batch null forces", false, true, true, inf, 1.0,
         "gpr engine: oracle energy is not finite"},
        {"saddle batch force", false, true, false, 0.2, nan,
         "gpr engine: oracle force is not finite"},
    };

    const int z[5] = {1, 1, 1, 1, 1};
    const double x = 0.2;
    const double xb[2] = {0.2, -0.3};
    for (const auto& c: cases) {
        SCOPED_TRACE(c.name);
        auto header = makeResidualPriorHeader1d();
        header.hill_policy = c.hill ? RGPOT_GPR_HILL_TRUE : RGPOT_GPR_HILL_GP;
        std::string err;
        auto eng = pot::EnginePotential::open(
            path, makeResidualPriorConfig1d(header, 0.0, -2.0), err);
        ASSERT_NE(eng, nullptr) << err;
        if (c.hill) {
            ASSERT_EQ(eng->hint(phaseHint(RGPOT_GPR_PHASE_HILL), err),
                      RGPOT_ENGINE_OK)
                << err;
        }
        ScriptedOracle bad{c.energy, c.force, 0};
        RgpotEngineCallbacks cb{};
        cb.ctx = &bad;
        cb.oracle = scriptedOracle;
        ASSERT_EQ(eng->setCallbacks(cb), RGPOT_ENGINE_OK);

        double var = 4.5;
        double vars[2] = {4.5, 4.5};
        double f = 9.0;
        double fb[2] = {9.0, 9.0};
        double e = 0.0;
        double eb[2] = {0.0, 0.0};
        const int status =
            c.batch ? eng->forceBatch(2, 5, xb, z, nullptr,
                                      c.null_forces ? nullptr : fb, eb, vars)
                    : eng->force(5, &x, z, nullptr,
                                 c.null_forces ? nullptr : &f, &e, &var);
        EXPECT_EQ(status, RGPOT_ENGINE_ERR_INVALID);
        EXPECT_EQ(eng->lastError(), c.message);
        EXPECT_EQ(eng->lastError().find("learn_points"), std::string::npos);
        EXPECT_DOUBLE_EQ(var, 4.5);
        EXPECT_DOUBLE_EQ(vars[0], 4.5);
        EXPECT_DOUBLE_EQ(vars[1], 4.5);
        if (!c.null_forces) {
            EXPECT_DOUBLE_EQ(f, 9.0);
            EXPECT_DOUBLE_EQ(fb[0], 9.0);
            EXPECT_DOUBLE_EQ(fb[1], 9.0);
        }
        RgpotEngineGprStats st{};
        ASSERT_EQ(eng->gprStats(st), RGPOT_ENGINE_OK);
        EXPECT_EQ(st.true_energy_calls, 0u);
        EXPECT_EQ(st.observations, 0u);

        ScriptedOracle good{0.2, -0.4, 0};
        cb.ctx = &good;
        ASSERT_EQ(eng->setCallbacks(cb), RGPOT_ENGINE_OK);
        double ok_var = -1.0;
        double ok_f = 0.0;
        double ok_e = 0.0;
        EXPECT_EQ(eng->force(5, &x, z, nullptr, &ok_f, &ok_e, &ok_var),
                  RGPOT_ENGINE_OK)
            << eng->lastError();
        EXPECT_DOUBLE_EQ(ok_var, 0.0);
        EXPECT_DOUBLE_EQ(ok_e, 0.2);
        EXPECT_DOUBLE_EQ(ok_f, -0.4);
        EXPECT_EQ(good.calls, 1);
        ASSERT_EQ(eng->gprStats(st), RGPOT_ENGINE_OK);
        EXPECT_EQ(st.true_energy_calls, 1u);
        EXPECT_EQ(st.observations, c.hill ? 0u : 1u);
    }
}

TEST(GprEngineResidualPrior, MissingOracleIsNotFatal)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    std::string err;
    auto eng = pot::EnginePotential::open(
        path, makeResidualPriorConfig1d(makeResidualPriorHeader1d(), 0.0, -2.0),
        err);
    ASSERT_NE(eng, nullptr) << err;

    const int z[5] = {1, 1, 1, 1, 1};
    const double x = 0.2;
    double e = 0.0;
    double f = 9.0;
    double var = 4.5;
    EXPECT_EQ(eng->force(5, &x, z, nullptr, &f, &e, &var),
              RGPOT_ENGINE_ERR_INVALID);
    EXPECT_NE(eng->lastError().find("no oracle"), std::string::npos)
        << eng->lastError();
    EXPECT_DOUBLE_EQ(var, 4.5);
    EXPECT_DOUBLE_EQ(f, 9.0);

    const double xb[2] = {0.2, -0.3};
    double eb[2] = {0.0, 0.0};
    double fb[2] = {9.0, 9.0};
    double vb[2] = {4.5, 4.5};
    EXPECT_EQ(eng->forceBatch(2, 5, xb, z, nullptr, fb, eb, vb),
              RGPOT_ENGINE_ERR_INVALID);
    EXPECT_NE(eng->lastError().find("no oracle"), std::string::npos)
        << eng->lastError();
    EXPECT_DOUBLE_EQ(vb[0], 4.5);
    EXPECT_DOUBLE_EQ(vb[1], 4.5);
    EXPECT_DOUBLE_EQ(fb[0], 9.0);
    EXPECT_DOUBLE_EQ(fb[1], 9.0);

    ScriptedOracle good{0.2, -0.4, 0};
    RgpotEngineCallbacks cb{};
    cb.ctx = &good;
    cb.oracle = scriptedOracle;
    ASSERT_EQ(eng->setCallbacks(cb), RGPOT_ENGINE_OK);
    var = -1.0;
    EXPECT_EQ(eng->force(5, &x, z, nullptr, &f, &e, &var), RGPOT_ENGINE_OK)
        << eng->lastError();
    EXPECT_DOUBLE_EQ(var, 0.0);
    EXPECT_DOUBLE_EQ(e, 0.2);
    EXPECT_DOUBLE_EQ(f, -0.4);
    EXPECT_EQ(good.calls, 1);
}

TEST(GprEngineResidualPrior, CallbackScratchIsCartesian)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    ASSERT_NE(handle, nullptr) << dlerror();

    using create_fn =
        RgpotEnginePot* (*)(const void*, std::size_t, char*, std::size_t);
    using destroy_fn = void (*)(RgpotEnginePot*);
    using force_fn = int (*)(RgpotEnginePot*, long, const double*, const int*,
                             double*, double*, double*, const double*,
                             rgpot_engine_coord_transform, void*);
    using batch_fn = int (*)(
        RgpotEnginePot*, long, long, const double*, const int*, double*,
        double*, double*, const double*, rgpot_engine_coord_transform, void*);
    using cb_fn = int (*)(RgpotEnginePot*, const RgpotEngineCallbacks*);
    using err_fn = std::size_t (*)(const RgpotEnginePot*, char*, std::size_t);

    auto create =
        reinterpret_cast<create_fn>(dlsym(handle, "rgpot_engine_create"));
    auto destroy =
        reinterpret_cast<destroy_fn>(dlsym(handle, "rgpot_engine_destroy"));
    auto force =
        reinterpret_cast<force_fn>(dlsym(handle, "rgpot_engine_force"));
    auto batch =
        reinterpret_cast<batch_fn>(dlsym(handle, "rgpot_engine_force_batch"));
    auto set_callbacks =
        reinterpret_cast<cb_fn>(dlsym(handle, "rgpot_engine_set_callbacks"));
    auto last_error =
        reinterpret_cast<err_fn>(dlsym(handle, "rgpot_engine_last_error"));
    ASSERT_NE(create, nullptr);
    ASSERT_NE(destroy, nullptr);
    ASSERT_NE(force, nullptr);
    ASSERT_NE(batch, nullptr);
    ASSERT_NE(set_callbacks, nullptr);
    ASSERT_NE(last_error, nullptr);

    struct Guard {
        destroy_fn destroy = nullptr;
        RgpotEnginePot* pot = nullptr;
        err_fn last_error = nullptr;
        ~Guard()
        {
            if (pot != nullptr && destroy != nullptr) destroy(pot);
        }
        std::string error() const
        {
            char buf[256] = {0};
            if (pot != nullptr && last_error != nullptr) {
                last_error(pot, buf, sizeof buf);
            }
            return buf;
        }
    } guard{destroy, nullptr, last_error};

    const auto cfg =
        makeResidualPriorConfig1d(makeResidualPriorHeader1d(), 0.0, -2.0);
    char buf[256] = {0};
    guard.pot = create(cfg.data(), cfg.size(), buf, sizeof buf);
    ASSERT_NE(guard.pot, nullptr) << buf;

    CartWalk walk;
    RgpotEngineCallbacks cb{};
    cb.ctx = &walk;
    cb.oracle = cartOracle;
    ASSERT_EQ(set_callbacks(guard.pot, &cb), RGPOT_ENGINE_OK);

    // The host buffer is one packed coordinate. Poison sits immediately
    // after it, so a callback that reads 3*nAtoms from the host pointer
    // sums those eights. The force poison sits after the one slot the
    // caller owns; only a cartesian write into that buffer touches it.
    struct Host1 {
        double x;
        double poison[32];
    };
    struct Force1 {
        double f;
        double poison[32];
    };
    Host1 host{};
    host.x = 0.37;
    Force1 out{};
    out.f = 9.0;
    for (double& slot: host.poison)
        slot = 8.0;
    for (double& slot: out.poison)
        slot = 12345.0;
    const int z[5] = {1, 1, 1, 1, 1};
    double energy = 0.0;
    double variance = -1.0;
    ASSERT_EQ(force(guard.pot, 5, &host.x, z, &out.f, &energy, &variance,
                    nullptr, cartTransform, &walk),
              RGPOT_ENGINE_OK)
        << guard.error();
    EXPECT_EQ(walk.transforms, 1);
    EXPECT_EQ(walk.oracles, 1);
    EXPECT_EQ(walk.cart, 15u);
    EXPECT_DOUBLE_EQ(walk.transform_sum[0], host.x);
    EXPECT_DOUBLE_EQ(walk.seen_coord[0], host.x);
    EXPECT_TRUE(walk.padding_zero);
    EXPECT_TRUE(walk.saw_marker);
    EXPECT_DOUBLE_EQ(out.f, 1.25);
    EXPECT_DOUBLE_EQ(energy, 0.05);
    EXPECT_DOUBLE_EQ(variance, 0.0);
    for (double slot: host.poison)
        EXPECT_DOUBLE_EQ(slot, 8.0);
    for (double slot: out.poison)
        EXPECT_DOUBLE_EQ(slot, 12345.0);

    walk = CartWalk{};
    struct Host2 {
        double x[2];
        double poison[32];
    };
    struct Force2 {
        double f[2];
        double poison[32];
    };
    Host2 hosts{};
    hosts.x[0] = 0.41;
    hosts.x[1] = -1.25;
    Force2 outs{};
    outs.f[0] = 9.0;
    outs.f[1] = 9.0;
    for (double& slot: hosts.poison)
        slot = 8.0;
    for (double& slot: outs.poison)
        slot = 12345.0;
    double energies[2] = {0.0, 0.0};
    double variances[2] = {-1.0, -1.0};
    ASSERT_EQ(batch(guard.pot, 2, 5, hosts.x, z, outs.f, energies, variances,
                    nullptr, cartTransform, &walk),
              RGPOT_ENGINE_OK)
        << guard.error();
    EXPECT_EQ(walk.transforms, 2);
    EXPECT_EQ(walk.oracles, 2);
    EXPECT_EQ(walk.transform_stride, static_cast<std::ptrdiff_t>(walk.cart));
    EXPECT_EQ(walk.position_stride, static_cast<std::ptrdiff_t>(walk.cart));
    EXPECT_EQ(walk.force_stride, static_cast<std::ptrdiff_t>(walk.cart));
    EXPECT_DOUBLE_EQ(walk.transform_sum[0], hosts.x[0]);
    EXPECT_DOUBLE_EQ(walk.transform_sum[1], hosts.x[1]);
    EXPECT_DOUBLE_EQ(walk.seen_coord[0], hosts.x[0]);
    EXPECT_DOUBLE_EQ(walk.seen_coord[1], hosts.x[1]);
    EXPECT_TRUE(walk.padding_zero);
    EXPECT_TRUE(walk.saw_marker);
    EXPECT_DOUBLE_EQ(outs.f[0], 1.25);
    EXPECT_DOUBLE_EQ(outs.f[1], 2.25);
    EXPECT_DOUBLE_EQ(variances[0], 0.0);
    EXPECT_DOUBLE_EQ(variances[1], 0.0);
    for (double slot: hosts.poison)
        EXPECT_DOUBLE_EQ(slot, 8.0);
    for (double slot: outs.poison)
        EXPECT_DOUBLE_EQ(slot, 12345.0);
}

namespace {

/// Three atoms joined by quartic springs of unit length. Energy and force are
/// polynomials in the coordinates, so an answer of the engine is compared with
/// the truth and not with a stored number.
struct QuarticTriangle {
    static constexpr long kAtoms = 3;
    static constexpr std::size_t kDof = 9;
    static constexpr int kAtomicNrs[kAtoms] = {8, 1, 1};

    long calls = 0;

    static void evaluate(const double* x, double& energy, double* force)
    {
        energy = 0.0;
        std::fill_n(force, kDof, 0.0);
        for (long i = 0; i < kAtoms; ++i) {
            for (long j = i + 1; j < kAtoms; ++j) {
                double bond[3] = {0.0, 0.0, 0.0};
                double excess = -1.0;
                for (long c = 0; c < 3; ++c) {
                    bond[c] = x[3 * i + c] - x[3 * j + c];
                    excess += bond[c] * bond[c];
                }
                energy += 0.25 * excess * excess;
                for (long c = 0; c < 3; ++c) {
                    force[3 * i + c] -= excess * bond[c];
                    force[3 * j + c] += excess * bond[c];
                }
            }
        }
    }

    static int oracle(void* ctx, long, const double* x, const int*,
                      double* force, double* energy, const double*)
    {
        ++static_cast<QuarticTriangle*>(ctx)->calls;
        evaluate(x, *energy, force);
        return 0;
    }

    /// A right-angled triangle with every coordinate moved by at most
    /// \p amplitude. The raw generator words give the same geometries with
    /// every standard library.
    static std::vector<double> geometry(std::mt19937& rng, double amplitude)
    {
        std::vector<double> x = {0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0};
        for (double& coordinate: x) {
            const double unit = static_cast<double>(rng()) / 4294967295.0;
            coordinate += amplitude * (2.0 * unit - 1.0);
        }
        return x;
    }
};

/// The learning engine after \p rows oracle calls and one incorporation
/// boundary.
std::unique_ptr<pot::EnginePotential> trainedEngine(
    const std::vector<unsigned char>& config, QuarticTriangle& truth,
    std::mt19937& rng, int rows, double amplitude)
{
    std::string err;
    auto engine = pot::EnginePotential::open(enginePath(), config, err);
    if (engine == nullptr) {
        ADD_FAILURE() << err;
        return nullptr;
    }
    RgpotEngineCallbacks callbacks{};
    callbacks.ctx = &truth;
    callbacks.oracle = QuarticTriangle::oracle;
    EXPECT_EQ(engine->setCallbacks(callbacks), RGPOT_ENGINE_OK);
    for (int row = 0; row < rows; ++row) {
        const std::vector<double> x = QuarticTriangle::geometry(rng, amplitude);
        std::vector<double> force(QuarticTriangle::kDof, 0.0);
        double energy = 0.0;
        double variance = -1.0;
        EXPECT_EQ(engine->force(QuarticTriangle::kAtoms, x.data(),
                                QuarticTriangle::kAtomicNrs, nullptr,
                                force.data(), &energy, &variance),
                  RGPOT_ENGINE_OK)
            << engine->lastError();
        EXPECT_DOUBLE_EQ(variance, 0.0);
    }
    // Rows do not answer before a boundary, so each of them is an oracle call.
    EXPECT_EQ(truth.calls, rows);
    EXPECT_EQ(engine->hint({}, err), RGPOT_ENGINE_OK) << err;
    EXPECT_GT(engine->modelState(), 0u);
    return engine;
}

std::vector<unsigned char> gateConfig(double lo, double hi)
{
    RgpotEngineGprGate gate{};
    gate.magic = RGPOT_ENGINE_GPR_GATE_MAGIC;
    gate.version = RGPOT_ENGINE_GPR_GATE_VERSION;
    gate.sigmaLoFactor = lo;
    gate.sigmaHiFactor = hi;
    gate.refitTrainingRevisions = 5;
    std::vector<unsigned char> config(sizeof gate);
    std::memcpy(config.data(), &gate, sizeof gate);
    return config;
}

/// An answer of the engine beside the truth at the same geometry.
struct ComparedAnswer {
    bool from_oracle = false;
    double variance = -1.0;
    double energy_miss = 0.0;
    double largest_force_miss = 0.0;
    double squared_force_miss = 0.0;
    double squared_force = 0.0;
};

ComparedAnswer compareAnswer(pot::EnginePotential& engine,
                             QuarticTriangle& truth,
                             const std::vector<double>& x)
{
    ComparedAnswer answer;
    std::vector<double> force(QuarticTriangle::kDof, 0.0);
    double energy = 0.0;
    const long before = truth.calls;
    EXPECT_EQ(engine.force(QuarticTriangle::kAtoms, x.data(),
                           QuarticTriangle::kAtomicNrs, nullptr, force.data(),
                           &energy, &answer.variance),
              RGPOT_ENGINE_OK)
        << engine.lastError();
    answer.from_oracle = truth.calls != before;

    double true_energy = 0.0;
    std::vector<double> true_force(QuarticTriangle::kDof, 0.0);
    QuarticTriangle::evaluate(x.data(), true_energy, true_force.data());
    answer.energy_miss = std::abs(energy - true_energy);
    for (std::size_t i = 0; i < force.size(); ++i) {
        const double miss = force[i] - true_force[i];
        answer.largest_force_miss =
            std::max(answer.largest_force_miss, std::abs(miss));
        answer.squared_force_miss += miss * miss;
        answer.squared_force += true_force[i] * true_force[i];
    }
    return answer;
}

}  // namespace

// The first boundary turns the rows into the surface a host then drives on.
// With a gate that never asks again every answer is the model's. The prior
// alone, the mean energy with no force at all, leaves the whole squared force
// of the oracle unexplained. One row already carries the repulsion of the two
// hydrogens, which is most of it here, so a model that has learned its rows
// leaves less than half.
TEST(GprEngineLearning, AnswersOfTheModelFollowTheOracleAfterTheFirstBoundary)
{
    ASSERT_FALSE(enginePath().empty())
        << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    for (const int rows: {1, 4, 8}) {
        SCOPED_TRACE(rows);
        std::mt19937 rng(20261223);
        QuarticTriangle truth;
        const auto engine =
            trainedEngine(gateConfig(1e6, 1e6), truth, rng, rows, 0.1);
        ASSERT_NE(engine, nullptr);
        double unexplained = 0.0;
        double total = 0.0;
        for (int probe = 0; probe < 40; ++probe) {
            const ComparedAnswer answer = compareAnswer(
                *engine, truth, QuarticTriangle::geometry(rng, 0.1));
            EXPECT_FALSE(answer.from_oracle) << "the gate was open";
            EXPECT_GT(answer.variance, 0.0) << "geometry " << probe;
            unexplained += answer.squared_force_miss;
            total += answer.squared_force;
        }
        EXPECT_LT(unexplained, 0.5 * total);
    }
}

// A host that passes no configuration gets the default gate. An answer is the
// oracle's, exact and without variance, or the model's. The gate lets the model
// answer while no force component deviates by more than the noise of the
// default model, at most sqrt(2e-4) = 0.0141 eV/A, so an error of 0.1 eV/A in
// a component stands at seven standard deviations or more.
TEST(GprEngineLearning, DefaultGateAsksTheOracleForWhatTheModelHasNotLearned)
{
    ASSERT_FALSE(enginePath().empty())
        << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    int from_model = 0;
    int from_oracle = 0;
    for (const int rows: {1, 4, 8, 16}) {
        SCOPED_TRACE(rows);
        std::mt19937 rng(20261223);
        QuarticTriangle truth;
        const auto engine = trainedEngine({}, truth, rng, rows, 0.1);
        ASSERT_NE(engine, nullptr);
        for (int probe = 0; probe < 40; ++probe) {
            const ComparedAnswer answer = compareAnswer(
                *engine, truth, QuarticTriangle::geometry(rng, 0.1));
            if (answer.from_oracle) {
                ++from_oracle;
                EXPECT_DOUBLE_EQ(answer.variance, 0.0);
                EXPECT_DOUBLE_EQ(answer.energy_miss, 0.0);
                EXPECT_DOUBLE_EQ(answer.largest_force_miss, 0.0);
                continue;
            }
            ++from_model;
            EXPECT_GT(answer.variance, 0.0) << "geometry " << probe;
            EXPECT_LT(answer.largest_force_miss, 0.1) << "geometry " << probe;
        }
    }
    EXPECT_GT(from_model, 0);
    EXPECT_GT(from_oracle, 0);
}
