// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "gpridge_c.h"

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "gpr_sbom_digest.h"
#include "gpridge.hpp"
#include "gpridge_testing.h"
#include "gpridge_version.h"

#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_LINALG_SLATE)
#include <mpi.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#include "../../managers/io/GpState.h"
#include "../../managers/io/ReadConLoader.h"
#include "../../structures/Structures.h"
#include "../AtomicDimer.h"
#include "../ParameterDefaults.h"
#include "../auxiliary/MinImage.h"
#include "../auxiliary/ProblemSetUp.h"
#include "../bo/BayesianQuadrature.h"
#include "../bo/FreeEnergySurrogate.h"
#include "../bo/ParameterSearch.h"
#include "../bo/ScalarSurrogate.h"
#include "../linalg/LinalgThreads.h"
#include "../linalg/TileParallel.h"
#include "../linalg/TeamFactor.h"
#include "../linalg/TrainingProduct.h"
#include "../ml/GaussianProcessRegression.h"
#include "../ml/HessianSurrogate.h"
#include "../ml/PhaseTimers.h"
#include "../ml/PosteriorDerivatives.h"
#include "../ml/RgminOpt.h"
#include "../ml/StudentTProcessRegression.h"
#include "../neb/BandLayout.h"
#include "../neb/GPNEB.h"
#include "../neb/LazyPotentialOracle.h"
#include "../neb/OCINEBController.h"
#include "../neb/PeriodicBand.h"
#include "../optimization/GPMinimizer.h"
#include "../optimization/HarmonicPrefactor.h"
#include "../potentials/AnalyticalPotentials.h"
#include "../potentials/AotiPackageIsa.h"
#include "../potentials/EnginePotential.h"
#include "../potentials/EngineRegistry.h"
#include "../potentials/PotentialWrapper.h"
#include "../potentials/RgpotAbi.h"
#include "../potentials/RgpotFactory.h"
#include "minimize_request.hpp"
#include "neb_request.hpp"

// ---------------------------------------------------------------------------
// Thread-local error string
// ---------------------------------------------------------------------------

// Static handle owners can call the C API during process shutdown, when the
// current thread's error string has already been destroyed.
static thread_local bool g_error_string_destroyed = false;

struct ThreadErrorString {
    std::string message;
    ~ThreadErrorString()
    {
        g_error_string_destroyed = true;
    }
};

static thread_local ThreadErrorString g_last_error;
static thread_local int g_last_status = 0;

// The version entry point reads this volatile pointer, so the generated
// digest survives section GC and LTO without adding a C ABI symbol.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::used]]
#endif
static const char gpr_sbom_marker[] =
    "GPR_SBOM_SHA256=" GPR_SBOM_SHA256
    ";GPR_SOURCE_DATE_EPOCH=" GPR_SOURCE_DATE_EPOCH;
static const char* volatile gpr_sbom_marker_reference = gpr_sbom_marker;

// Consumed by the next NEB search on this thread.
struct NebRequest {
    bool enable = false;
    double step = 0.0;
    int use_sidpp = -1;
    int vibrational_stencil = -1;
    bool rgmin_method_set = false;
    int rgmin_method = 0;
    bool restart_set = false;
    std::string restart;
};
static thread_local NebRequest g_neb_request;

void gpr::capi::detail::clear_sidpp_request() noexcept
{
    g_neb_request.use_sidpp = -1;
}

void gpr::capi::detail::clear_vibrational_stencil_request() noexcept
{
    g_neb_request.vibrational_stencil = -1;
}

using gpr::capi::detail::NebRequestScope;

// Consumed by the next gpr_minimize call on this thread.
struct MinimizeRequest {
    int max_inner_steps = -1;
};
static thread_local MinimizeRequest g_minimize_request;

int gpr::capi::detail::pending_minimize_request() noexcept
{
    return g_minimize_request.max_inner_steps;
}

int gpr::capi::detail::take_minimize_request() noexcept
{
    const int pending = g_minimize_request.max_inner_steps;
    g_minimize_request.max_inner_steps = -1;
    return pending;
}

using gpr::capi::detail::MinimizeRequestScope;

// Never throws: an allocation failure keeps an empty message.
static void set_error(const char* msg) noexcept
{
    if (g_error_string_destroyed) return;
    try {
        g_last_error.message = msg ? msg : "";
    } catch (...) {
        g_last_error.message.clear();
    }
}
static void clear_error() noexcept
{
    if (!g_error_string_destroyed) g_last_error.message.clear();
    g_last_status = 0;
}

static void clear_non_oracle_error() noexcept
{
    // Cleanup must not overwrite a pending oracle failure.
    if (g_last_status != GPR_ERR_ORACLE) clear_error();
}

// A status with its message.
static int fail(int status, const char* msg) noexcept
{
    set_error(msg);
    g_last_status = status;
    return status;
}

static const char* status_description(int status)
{
    switch (status) {
        case GPR_ERR_NULL_HANDLE:
            return "null handle";
        case GPR_ERR_INVALID_ARG:
            return "invalid argument (a null pointer, a non-positive size, "
                   "or a value out of range)";
        case GPR_ERR_NOT_TRAINED:
            return "the model has no training data";
        default:
            return "failed";
    }
}

// A status whose message names the entry point and the code.
static int fail_in(const char* function, int status)
{
    const std::string message =
        std::string(function) + ": " + status_description(status);
    return fail(status, message.c_str());
}

#define GPR_FAIL(code) fail_in(__func__, code)

// A C callback reports a failed evaluation by writing a non-finite value.
// The adapters turn that into an exception, which the dimer and NEB searches
// count as a rejected trial, and set the search's flag (the oracle may run
// on another thread). An error that escapes a search whose oracle failed is
// classified as GPR_ERR_ORACLE through the calling thread's mark.
static thread_local bool g_oracle_failed = false;

using OracleFlag = std::shared_ptr<std::atomic<bool>>;

static OracleFlag make_oracle_flag()
{
    return std::make_shared<std::atomic<bool>>(false);
}

[[noreturn]] static void throw_oracle_failure(const OracleFlag& flag,
                                              const char* what)
{
    if (flag) flag->store(true);
    throw std::runtime_error(std::string("oracle callback failed: ") + what);
}

// Run a search; an exception after an oracle failure marks this thread.
template <class Fn>
static auto run_search(const OracleFlag& flag, Fn&& fn) -> decltype(fn())
{
    if (flag) flag->store(false);
    try {
        return fn();
    } catch (...) {
        if (flag && flag->load()) g_oracle_failed = true;
        throw;
    }
}

static bool all_finite(const double* values, long count)
{
    for (long i = 0; i < count; ++i)
        if (!std::isfinite(values[i])) return false;
    return true;
}

// Status of the exception being handled; sets the message.
static int status_from_exception() noexcept
{
    try {
        throw;
    } catch (const std::bad_alloc&) {
        return fail(GPR_ERR_ALLOC, "memory allocation failed");
    } catch (const std::length_error& e) {
        return fail(GPR_ERR_SIZE_LIMIT, e.what());
    } catch (const std::invalid_argument& e) {
        return fail(GPR_ERR_INVALID_ARG, e.what());
    } catch (const std::domain_error& e) {
        return fail(GPR_ERR_INVALID_ARG, e.what());
    } catch (const gpr::bo::BayesianQuadratureCholeskyError& e) {
        return fail(GPR_ERR_CHOLESKY, e.what());
    } catch (const gpr::bo::BayesianQuadratureInferenceError& e) {
        return fail(GPR_ERR_OPTIMIZER, e.what());
    } catch (const gpr::bo::FreeEnergyCholeskyError& e) {
        return fail(GPR_ERR_CHOLESKY, e.what());
    } catch (const gpr::bo::FreeEnergyInferenceError& e) {
        return fail(GPR_ERR_OPTIMIZER, e.what());
    } catch (const gpr::bo::FreeEnergyRateUnsupportedError& e) {
        return fail(GPR_ERR_UNSUPPORTED, e.what());
    } catch (const gpr::bo::FreeEnergySaddleNotFoundError& e) {
        return fail(GPR_ERR_NOT_CONVERGED, e.what());
    } catch (const std::exception& e) {
        return fail(g_oracle_failed ? GPR_ERR_ORACLE : GPR_ERR_INTERNAL,
                    e.what());
    } catch (...) {
        return fail(GPR_ERR_INTERNAL, "unknown C++ exception");
    }
}

#define GPR_TRY              \
    clear_error();           \
    g_oracle_failed = false; \
    try {
#define GPR_CATCH                       \
    }                                   \
    catch (...)                         \
    {                                   \
        return status_from_exception(); \
    }

#define GPR_CATCH_NULL                 \
    }                                  \
    catch (...)                        \
    {                                  \
        (void)status_from_exception(); \
        return nullptr;                \
    }

// ---------------------------------------------------------------------------
// Opaque struct definitions
// ---------------------------------------------------------------------------

struct gpr_model_s {
    gpr_model_type_t type;
    std::unique_ptr<gpr::GaussianProcessRegression> model;
    gpr::AtomsConfiguration atoms_config;
    gpr::Observation training_data;
    bool initialized = false;
    bool trained = false;
    int n_coords = 0;
    /// Last gpr_hssvd_backend_t stored by init or the setter.
    int hssvd_backend = GPR_HSSVD_BACKEND_DEFAULT;
    /// Serializes the Section 6c derivative calls on this model.
    std::mutex derivative_mutex;
};

// The stored selection is the solver of the next training call. Applying it
// on a trained model would change a posterior conditioned with the previous
// solver.
static void apply_selected_hssvd_backend(gpr_model_s* model)
{
    model->model->setHssvdBackend(model->hssvd_backend !=
                                  GPR_HSSVD_BACKEND_CHOLESKY);
}

namespace {

// Restores the live solver when a training call returns without committing.
struct SelectedSolver {
    gpr::GaussianProcessRegression* gp = nullptr;
    bool previous = false;
    bool pending = false;

    SelectedSolver() = default;
    SelectedSolver(const SelectedSolver&) = delete;
    SelectedSolver& operator=(const SelectedSolver&) = delete;

    void apply(gpr_model_s* model)
    {
        gp = model->model.get();
        previous = gp->getHssvdBackend();
        apply_selected_hssvd_backend(model);
        pending = true;
    }

    void keep() noexcept
    {
        pending = false;
    }

    ~SelectedSolver()
    {
        if (pending && gp != nullptr) gp->setHssvdBackend(previous);
    }
};

bool finite_training_rows(const double* R, const double* E, const double* G,
                          int n_rows, int n_coords)
{
    if (n_rows <= 0 || n_coords <= 0) return true;
    if (static_cast<long long>(n_rows) >
        static_cast<long long>(std::numeric_limits<long>::max()) / n_coords)
        return false;
    const long count = static_cast<long>(n_rows) * n_coords;
    return all_finite(R, count) && all_finite(E, n_rows) &&
           all_finite(G, count);
}

int refuse_nonfinite_training(const double* R, const double* E, const double* G,
                              int n_rows, int n_coords)
{
    if (n_rows > 0 && n_coords > 0 &&
        static_cast<long long>(n_rows) >
            static_cast<long long>(std::numeric_limits<long>::max()) / n_coords)
        return fail(GPR_ERR_SIZE_LIMIT,
                    "training extent does not fit in a signed long");
    if (finite_training_rows(R, E, G, n_rows, n_coords)) return GPR_SUCCESS;
    return fail(GPR_ERR_INVALID_ARG,
                "GaussianProcessRegression::setHyperparameters requires finite "
                "joint observations");
}

}  // namespace

struct gpr_bq_s {
    std::unique_ptr<gpr::bo::BayesianQuadratureModel> model;
};

struct gpr_fes_s {
    std::unique_ptr<gpr::bo::FreeEnergySurrogate> model;
};

struct gpr_sgp_s {
    explicit gpr_sgp_s(int dimension, gpr::bo::RadialKind radial)
        : surrogate(dimension, radial)
    {
    }

    gpr::bo::ScalarSurrogate surrogate;
    /// Rows appended by gpr_sgp_observe_checked, row i in x.row(i).
    Eigen::MatrixXd x;
    Eigen::VectorXd y;
    /// One variance per row when row_noise is set; empty otherwise.
    Eigen::VectorXd noise;
    bool row_noise = false;
};

struct gpr_hgp_s {
    explicit gpr_hgp_s(const std::vector<int>& atom_types)
        : types(atom_types), model(atom_types)
    {
    }

    std::vector<int> types;
    gpr::HessianSurrogate model;
};

struct gpr_psearch_s {
    std::vector<gpr::bo::ParameterBound> bounds;
    gpr::bo::ParameterSearchConfig config;
    /// Installed when the first observation or proposal succeeds, after
    /// which the axes are fixed. A rejected call leaves this empty.
    std::unique_ptr<gpr::bo::ParameterSearch> search;
};

struct gpr_atoms_s {
    gpr::AtomsConfiguration config;
    int n_total = 0;
    int n_moving = 0;
    int n_pairtypes = 0;
    /// Frozen-atom activation radius of the descriptor (0: library default).
    double actdist_fro = 0.0;
    /// The descriptor gave atomic numbers (config.atomicNrs is 1 otherwise).
    bool has_atomic_nrs = false;
};

using gpr::neb::BandLayout;

// One computed prefactor half with its per-mode arrays (n_coords each).
struct StoredHalf {
    bool present = false;
    gpr_htst_half_t half{};
    std::vector<double> frequencies;
    std::vector<int> measured;
    std::string message;
};
using StoredHalves = std::array<StoredHalf, 3>;

struct gpr_neb_s {
    gpr::neb::GPNEBResult result;
    BandLayout layout;
    StoredHalves prefactor;
    bool gp_used = false;
    long callback_calls = 0;
    bool dimer_ran = false;
    bool dimer_converged = false;
    long dimer_oracle_calls = 0;
    long mmf_bursts = 0;
    long hssvd_factorizations = 0;
    long cholesky_factorizations = 0;
};

struct gpr_potential_s {
    pot::PotentialWrapper wrapper;
    /// Set when the callback reported a failed evaluation.
    OracleFlag failed;
};

// Handles the C API has handed out and not yet destroyed. The sets do not
// own the objects: a successful destroy erases the pointer and then deletes
// it, so a GP does not stay allocated for the rest of the process. A second
// destroy, or a later call with a pointer that is no longer in the set,
// reports an error and does not touch the freed object. The header allows
// one thread per handle; the mutex only covers the sets.
struct LiveHandles {
    // Reaching teardown violates the process-lifetime registry contract.
    ~LiveHandles()
    {
        std::abort();
    }

    std::mutex mutex;
    std::unordered_set<gpr_atoms_s*> atoms;
    std::unordered_set<gpr_model_s*> models;
    std::unordered_set<gpr_potential_s*> potentials;
    std::unordered_set<gpr_neb_s*> neb;
    std::unordered_set<gpr_bq_s*> bq;
    std::unordered_set<gpr_fes_s*> fes;
    std::unordered_set<gpr_sgp_s*> sgp;
    std::unordered_set<gpr_psearch_s*> psearch;
    std::unordered_set<gpr_hgp_s*> hgp;
};

static LiveHandles& live_handles()
{
    // Deliberately leaked: callbacks and atexit handlers can still call the
    // C API while other static objects are being torn down.
    static LiveHandles* handles = new LiveHandles();
    return *handles;
}

template <class T>
static T* publish_handle(std::unordered_set<T*>& table,
                         std::unique_ptr<T> owned)
{
    std::lock_guard<std::mutex> lock(live_handles().mutex);
    table.insert(owned.get());
    return owned.release();
}

template <class T>
static bool retire_handle(std::unordered_set<T*>& table, T* pointer)
{
    std::lock_guard<std::mutex> lock(live_handles().mutex);
    return table.erase(pointer) != 0;
}

template <class T>
static bool handle_is_live(const std::unordered_set<T*>& table, T* pointer)
{
    std::lock_guard<std::mutex> lock(live_handles().mutex);
    return table.find(pointer) != table.end();
}

// Null handles clear thread-local status and error; live handles preserve
// any existing error state. A non-null pointer not in the set is a use after
// free.
template <class T>
static bool usable_or_null(const char* function, const char* kind,
                           const std::unordered_set<T*>& table, T* pointer)
{
    try {
        if (!pointer) {
            clear_error();
            return false;
        }
        if (handle_is_live(table, pointer)) return true;
        const std::string message =
            std::string(function) + ": " + kind + " handle is not live";
        (void)fail(GPR_ERR_NULL_HANDLE, message.c_str());
        return false;
    } catch (const std::bad_alloc&) {
        (void)fail(GPR_ERR_ALLOC, "memory allocation failed");
        return false;
    } catch (...) {
        (void)fail(GPR_ERR_INTERNAL, "unknown C++ exception");
        return false;
    }
}

static int guard_model(const char* function, gpr_model_t model)
{
    if (!model) return fail_in(function, GPR_ERR_NULL_HANDLE);
    if (handle_is_live(live_handles().models, model)) return GPR_SUCCESS;
    const std::string message =
        std::string(function) + ": model handle is not live";
    return fail(GPR_ERR_NULL_HANDLE, message.c_str());
}

static int guard_bq(const char* function, gpr_bq_t bq)
{
    if (!bq) return fail_in(function, GPR_ERR_NULL_HANDLE);
    if (handle_is_live(live_handles().bq, bq)) return GPR_SUCCESS;
    const std::string message =
        std::string(function) + ": bq handle is not live";
    return fail(GPR_ERR_NULL_HANDLE, message.c_str());
}

static int guard_neb(const char* function, gpr_neb_t result)
{
    if (!result) return fail_in(function, GPR_ERR_NULL_HANDLE);
    if (handle_is_live(live_handles().neb, result)) return GPR_SUCCESS;
    const std::string message =
        std::string(function) + ": neb handle is not live";
    return fail(GPR_ERR_NULL_HANDLE, message.c_str());
}

// Null is left to the caller's existing check. A non-null dead handle is a
// use after free and must not be dereferenced.
static int reject_dead_atoms(const char* function, gpr_atoms_t atoms)
{
    if (!atoms || handle_is_live(live_handles().atoms, atoms))
        return GPR_SUCCESS;
    const std::string message =
        std::string(function) + ": atoms handle is not live";
    return fail(GPR_ERR_NULL_HANDLE, message.c_str());
}

static int reject_dead_potential(const char* function, gpr_potential_t pot)
{
    if (!pot || handle_is_live(live_handles().potentials, pot))
        return GPR_SUCCESS;
    const std::string message =
        std::string(function) + ": potential handle is not live";
    return fail(GPR_ERR_NULL_HANDLE, message.c_str());
}

static void destroy_retired(const char* function, const char* kind,
                            auto* pointer, bool retired)
{
    if (retired) {
        delete pointer;
        return;
    }
    const std::string message =
        std::string(function) + ": " + kind + " handle is not live";
    (void)fail(GPR_ERR_INVALID_ARG, message.c_str());
}

#define GPR_DESTROY(kind_literal, table_member, handle)               \
    do {                                                              \
        try {                                                         \
            clear_non_oracle_error();                                 \
            auto* handle_ = (handle);                                 \
            if (!handle_) break;                                      \
            destroy_retired(                                          \
                __func__, kind_literal, handle_,                      \
                retire_handle(live_handles().table_member, handle_)); \
        } catch (const std::bad_alloc&) {                             \
            (void)fail(GPR_ERR_ALLOC, "memory allocation failed");    \
        } catch (...) {                                               \
            (void)fail(GPR_ERR_INTERNAL, "unknown C++ exception");    \
        }                                                             \
    } while (0)

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// A gpr_force_fn as a PotentialWrapper whose non-finite results throw.
static pot::PotentialWrapper make_force_wrapper(gpr_force_fn fn,
                                                void* user_data,
                                                const OracleFlag& failed)
{
    return pot::PotentialWrapper(
        [fn, user_data, failed](long N, const double* R, const int* aNrs,
                                double* F, double* U, double* energy_noise_rms,
                                const double* box) {
            if (!fn) throw_oracle_failure(failed, "null force callback");
            fn(N, R, aNrs, F, U, energy_noise_rms, box, user_data);
            if (F && (N < 0 || N > std::numeric_limits<long>::max() / 3))
                throw_oracle_failure(failed, "invalid force length");
            if ((U && !std::isfinite(*U)) ||
                (energy_noise_rms && !std::isfinite(*energy_noise_rms)) ||
                (F && !all_finite(F, 3 * N)))
                throw_oracle_failure(failed, "non-finite energy or force");
        });
}

// Build AtomsConfiguration from the C descriptor
static gpr::AtomsConfiguration make_atoms_config(const gpr_atoms_config_t* cfg)
{
    gpr::AtomsConfiguration ac;
    int n = cfg->n_atoms_total;

    // Count moving atoms and determine types
    std::vector<int> types(n, 0);
    std::vector<bool> frozen(n, false);

    if (cfg->atom_types) {
        for (int i = 0; i < n; ++i)
            types[i] = cfg->atom_types[i];
    }
    if (cfg->is_frozen) {
        for (int i = 0; i < n; ++i)
            frozen[i] = (cfg->is_frozen[i] != 0);
    }

    // Count distinct atom types for pairtype matrix. atom_types is documented
    // as a dense index (0, 1, ...), and the pairtype enumeration below is
    // dense over [0, max_type], so a caller who passes atomic numbers here
    // instead of type indices gets a (Z+1)^2 pairtype matrix -- 3160 pairtypes
    // for a system containing platinum. An ARD lengthscale sized for the real
    // number of pairtypes then fails the bound in dist_at for every pair, the
    // distances come back all zero, and the kernel silently degenerates to a
    // constant. With n atoms there are at most n distinct types, so a dense
    // index cannot exceed n - 1; reject anything else rather than compute a
    // wrong answer quietly.
    int max_type = 0;
    for (int i = 0; i < n; ++i) {
        if (types[i] < 0) {
            throw std::invalid_argument(
                "atom_types must be non-negative dense type indices "
                "(0, 1, ...)");
        }
        if (types[i] > max_type) max_type = types[i];
    }
    if (max_type >= n) {
        throw std::invalid_argument(
            "atom_types must be dense type indices (0, 1, ...), so the "
            "largest index must be below n_atoms_total; atomic numbers "
            "belong in the atomic_nrs field");
    }
    int n_types = max_type + 1;
    const long long n_pair = static_cast<long long>(n_types) *
                             (static_cast<long long>(n_types) + 1) / 2;
    if (n_pair > std::numeric_limits<int>::max()) {
        throw std::length_error("pairtype count does not fit in a signed int");
    }

    // Build pairtype matrix (upper triangle, symmetric)
    ac.pairtype.resize(n_types, n_types);
    ac.pairtype.setConstant(-1);
    int pt = 0;
    for (int i = 0; i < n_types; ++i) {
        for (int j = i; j < n_types; ++j) {
            ac.pairtype(i, j) = pt;
            ac.pairtype(j, i) = pt;
            ++pt;
        }
    }
    ac.n_pt = pt;

    // Count moving atoms
    int n_moving = 0;
    for (int i = 0; i < n; ++i) {
        if (!frozen[i]) ++n_moving;
    }

    // Set up atoms_mov
    ac.atoms_mov.type.resize(1, n_moving);
    {
        int idx = 0;
        for (int i = 0; i < n; ++i) {
            if (!frozen[i]) {
                ac.atoms_mov.type(0, idx) = types[i];
                ++idx;
            }
        }
    }

    // Set up is_frozen and the per-atom type
    ac.is_frozen.resize(1, n);
    ac.type.resize(1, n);
    for (int i = 0; i < n; ++i) {
        ac.is_frozen(0, i) = frozen[i] ? FROZEN_ATOM : MOVING_ATOM;
        ac.type(0, i) = types[i];
    }

    // Positions
    if (cfg->positions) {
        if (!all_finite(cfg->positions, 3L * static_cast<long>(n)))
            throw std::invalid_argument("positions must be finite");
        ac.positions.resize(1, 3 * n);
        for (int i = 0; i < 3 * n; ++i) {
            ac.positions(0, i) = cfg->positions[i];
        }
        const int n_frozen = n - n_moving;
        if (n_frozen > 0) {
            ac.atoms_froz_active.resize(n_frozen);
            ac.atoms_mov.positions.resize(1, 3 * n_moving);
            int mov_idx = 0;
            int froz_idx = 0;
            for (int i = 0; i < n; ++i) {
                const auto pos = gpr::coord::at(ac.positions, i);
                if (frozen[i]) {
                    gpr::coord::set(ac.atoms_froz_active.positions, 0, froz_idx,
                                    pos);
                    ac.atoms_froz_active.type(0, froz_idx) = types[i];
                    ++froz_idx;
                } else {
                    gpr::coord::set(ac.atoms_mov.positions, 0, mov_idx, pos);
                    ++mov_idx;
                }
            }
        }
    }

    // Atomic numbers
    if (cfg->atomic_nrs) {
        ac.atomicNrs.resize(1, n);
        for (int i = 0; i < n; ++i) {
            ac.atomicNrs(0, i) = cfg->atomic_nrs[i];
        }
    } else {
        ac.atomicNrs.resize(1, n);
        ac.atomicNrs.setConstant(1);
    }

    // ID
    ac.id.resize(1, n);
    for (int i = 0; i < n; ++i)
        ac.id(0, i) = i;

    return ac;
}

// Build InputParameters from gpr_model_config_t
static gpr::InputParameters make_input_params(const gpr_model_config_t* cfg)
{
    gpr::InputParameters params;
    params.gp_sigma2.value = cfg->sigma2;
    params.jitter_sigma2.value = cfg->jitter_sigma2;
    params.sigma2.value = cfg->sigma2;
    params.magnSigma2.value = cfg->magn_sigma2;
    params.constSigma2.value = cfg->const_sigma2;
    params.prior_mu.value = cfg->prior_mu;
    params.prior_nu.value = cfg->prior_nu;
    params.prior_s2.value = cfg->prior_s2;
    params.max_iter.value = cfg->max_iter;
    params.tolerance_func.value = cfg->tol_func;
    params.tolerance_sol.value = cfg->tol_sol;
    params.report_level.value = cfg->report_level;

    // gpr_model_init rejects anything else, so this is the only reachable
    // value. It was a two-branch selection whose branches were identical.
    params.optimization_alg.value = "SCG_opt";

    return params;
}

// The atoms configuration a search runs on. The search places moving atoms
// into the full configuration; a descriptor without reference positions
// takes them from R_full. The moving and frozen sets carry their
// positions, as initialize_atoms_config fills them for the Python driver.
static gpr::AtomsConfiguration search_atoms_config(const gpr_atoms_s& atoms,
                                                   const double* R_full)
{
    const gpr::Index_t n_total = atoms.n_total;
    const gpr::Index_t n_moving = atoms.n_moving;
    gpr::AtomsConfiguration atoms_config = atoms.config;
    if (atoms_config.positions.size() == 0)
        atoms_config.positions =
            Eigen::Map<const gpr::FieldMatrixd>(R_full, 1, 3 * n_total);
    const gpr::Index_t n_frozen = n_total - n_moving;
    gpr::FieldMatrixIdx moving_types = atoms_config.atoms_mov.type;
    atoms_config.atoms_mov.resize(n_moving);
    atoms_config.atoms_mov.type = moving_types;
    atoms_config.atoms_froz_active.clear();
    if (n_frozen > 0) atoms_config.atoms_froz_inactive.resize(n_frozen);
    gpr::Index_t moving = 0;
    gpr::Index_t frozen = 0;
    for (gpr::Index_t i = 0; i < n_total; ++i) {
        const auto position = gpr::coord::at(atoms_config.positions, i);
        if (atoms_config.is_frozen(0, i) == FROZEN_ATOM) {
            gpr::coord::set(atoms_config.atoms_froz_inactive.positions, 0,
                            frozen, position);
            atoms_config.atoms_froz_inactive.type(0, frozen) =
                atoms_config.type(0, i);
            ++frozen;
        } else {
            gpr::coord::set(atoms_config.atoms_mov.positions, 0, moving,
                            position);
            ++moving;
        }
    }
    return atoms_config;
}

// ======================================================================
// Section 0: Version and Error
// ======================================================================

extern "C" {

#ifndef GPRIDGE_VERSION
#error "gpridge_version.h must define GPRIDGE_VERSION"
#endif

const char* gpr_version(void)
{
    (void)gpr_sbom_marker_reference;
    return GPRIDGE_VERSION;
}

const char* gpr_build_report(void)
{
    static const std::string report = [] {
        std::ostringstream out;
        out << "gpridge " << GPRIDGE_VERSION << '\n';
#ifdef GPRIDGE_GIT_COMMIT
        if (GPRIDGE_GIT_COMMIT[0] != '\0')
            out << "commit " << GPRIDGE_GIT_COMMIT << '\n';
#endif
        out << "eigen " << EIGEN_WORLD_VERSION << '.' << EIGEN_MAJOR_VERSION
            << '.' << EIGEN_MINOR_VERSION << '\n';
        try {
            const gpr::rgmin_abi::Stamp stamp = gpr::rgmin_abi::libraryStamp();
            out << "rgmin " << gpr::rgmin_abi::describe(stamp) << '\n';
        } catch (const std::exception& error) {
            out << "rgmin unavailable: " << error.what() << '\n';
        }
#ifdef GPR_RGPOT_ABI_CHECKED
        try {
            const gpr::rgpot_abi::Stamp stamp = gpr::rgpot_abi::libraryStamp();
            out << "rgpot " << gpr::rgpot_abi::describe(stamp) << '\n';
        } catch (const std::exception& error) {
            out << "rgpot unavailable: " << error.what() << '\n';
        }
#endif
        return out.str();
    }();
    return report.c_str();
}

void gpr_version_components(int* major, int* minor, int* patch)
{
    int parts[3] = {0, 0, 0};
    const char* text = GPRIDGE_VERSION;
    for (int i = 0; i < 3 && *text; ++i) {
        while (*text >= '0' && *text <= '9')
            parts[i] = 10 * parts[i] + (*text++ - '0');
        if (*text == '.') ++text;
    }
    if (major) *major = parts[0];
    if (minor) *minor = parts[1];
    if (patch) *patch = parts[2];
}

void gpr_abi_version(int* major, int* minor)
{
    if (major) *major = GPR_C_ABI_MAJOR;
    if (minor) *minor = GPR_C_ABI_MINOR;
}

int gpr_abi_check(int header_major, int header_minor)
{
    clear_error();
    if (header_major == GPR_C_ABI_MAJOR && header_minor >= 0 &&
        header_minor <= GPR_C_ABI_MINOR)
        return GPR_SUCCESS;
    try {
        const std::string message =
            "gpridge C ABI mismatch: caller compiled against " +
            std::to_string(header_major) + "." + std::to_string(header_minor) +
            ", loaded library implements " + std::to_string(GPR_C_ABI_MAJOR) +
            "." + std::to_string(GPR_C_ABI_MINOR);
        return fail(GPR_ERR_ABI, message.c_str());
    } catch (const std::bad_alloc&) {
        return fail(GPR_ERR_ALLOC, "memory allocation failed");
    } catch (...) {
        return fail(GPR_ERR_INTERNAL, "unknown C++ exception");
    }
}

const char* gpr_last_error(void)
{
    return g_error_string_destroyed ? "" : g_last_error.message.c_str();
}

const char* gpr_last_error_message(void)
{
    return gpr_last_error();
}

size_t gpr_last_error_copy(char* buf, size_t capacity)
{
    const char* message = gpr_last_error();
    const std::size_t length = std::strlen(message);
    if (buf && capacity > 0) {
        const std::size_t n = std::min(length, capacity - 1);
        std::memcpy(buf, message, n);
        buf[n] = '\0';
    }
    return length;
}

const char* gpr_status_name(int status)
{
    switch (status) {
        case GPR_SUCCESS:
            return "GPR_SUCCESS";
        case GPR_ERR_NULL_HANDLE:
            return "GPR_ERR_NULL_HANDLE";
        case GPR_ERR_INVALID_ARG:
            return "GPR_ERR_INVALID_ARG";
        case GPR_ERR_NOT_TRAINED:
            return "GPR_ERR_NOT_TRAINED";
        case GPR_ERR_ALLOC:
            return "GPR_ERR_ALLOC";
        case GPR_ERR_CHOLESKY:
            return "GPR_ERR_CHOLESKY";
        case GPR_ERR_OPTIMIZER:
            return "GPR_ERR_OPTIMIZER";
        case GPR_ERR_NOT_CONVERGED:
            return "GPR_ERR_NOT_CONVERGED";
        case GPR_ERR_SIZE_LIMIT:
            return "GPR_ERR_SIZE_LIMIT";
        case GPR_ERR_ORACLE:
            return "GPR_ERR_ORACLE";
        case GPR_ERR_UNSUPPORTED:
            return "GPR_ERR_UNSUPPORTED";
        case GPR_ERR_ABI:
            return "GPR_ERR_ABI";
        case GPR_ERR_OUT_OF_SUPPORT:
            return "GPR_ERR_OUT_OF_SUPPORT";
        case GPR_ERR_UNIT_MISMATCH:
            return "GPR_ERR_UNIT_MISMATCH";
        case GPR_ERR_INTERNAL:
            return "GPR_ERR_INTERNAL";
        default:
            return "GPR_ERR_UNKNOWN";
    }
}

// ======================================================================
// Section 4: Config defaults
// ======================================================================

gpr_atoms_config_t gpr_atoms_config_defaults(void)
{
    gpr_atoms_config_t c;
    std::memset(&c, 0, sizeof(c));
    return c;
}

gpr_atoms_config_t gpr_atoms_simple(int n_atoms)
{
    gpr_atoms_config_t c = gpr_atoms_config_defaults();
    c.n_atoms_total = n_atoms;
    return c;
}

gpr_model_config_t gpr_model_config_defaults(void)
{
    gpr_model_config_t c;
    c.sigma2 = 1e-4;
    c.jitter_sigma2 = 1e-4;
    c.magn_sigma2 = 0.0;
    c.const_sigma2 = 0.0;
    c.prior_mu = 0.0;
    c.prior_nu = 20.0;
    c.prior_s2 = 1.0;
    c.optim_alg = GPR_OPT_SCG;
    c.max_iter = 400;
    c.tol_func = 1e-3;
    c.tol_sol = 1e-3;
    c.report_level = 0;
    c.tp_hyperprior_a = 1e-20;
    c.tp_hyperprior_b = 1e-20;
    c.use_zbl_prior_mean = 0;
    c.use_ff_prior_mean = 0;
    c.use_hssvd_backend = GPR_HSSVD_BACKEND_HSSVD;
    return c;
}

// ----- Build / runtime introspection ---------------------------------
// Static info (linalg backend) is compile-time; MPI / OMP queries are
// runtime. Implemented as straightforward forwards so binding callers
// don't have to link MPI / OpenMP themselves to ask basic
// "am I in a distributed context" questions.

const char* gpr_backend_name(void)
{
#if defined(GPR_LINALG_SLATE)
    return "slate";
#elif defined(GPR_LINALG_SCALAPACK)
    return "scalapack";
#elif defined(GPR_LINALG_KOKKOS)
    return "kokkos";
#elif defined(GPR_LINALG_CUSOLVER)
    return "cusolver";
#elif defined(GPR_LINALG_CHOLMOD)
    return "cholmod";
#elif defined(GPR_LINALG_STDPAR)
    return "stdpar";
#else
    return "eigen";
#endif
}

int gpr_backend_requires_mpi(void)
{
#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_LINALG_SLATE)
    return 1;
#else
    return 0;
#endif
}

int gpr_mpi_initialized(void)
{
#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_LINALG_SLATE)
    int flag = 0;
    if (MPI_Initialized(&flag) == MPI_SUCCESS) return flag ? 1 : 0;
    return 0;
#else
    return 0;
#endif
}

int gpr_mpi_world_rank(void)
{
#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_LINALG_SLATE)
    int initialized = 0;
    if (MPI_Initialized(&initialized) != MPI_SUCCESS || !initialized) return 0;
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    return rank;
#else
    return 0;
#endif
}

int gpr_mpi_world_size(void)
{
#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_LINALG_SLATE)
    int initialized = 0;
    if (MPI_Initialized(&initialized) != MPI_SUCCESS || !initialized) return 1;
    int size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    return size;
#else
    return 1;
#endif
}

int gpr_omp_max_threads(void)
{
#if defined(_OPENMP)
    return omp_get_max_threads();
#else
    return 1;
#endif
}

static gpr_dimer_config_t dimer_config_from_parameters(
    const gpr::InputParameters& p)
{
    gpr_dimer_config_t c;
    std::memset(&c, 0, sizeof(c));
    c.dimer_sep = p.dimer_sep.value;
    c.T_dimer = p.T_dimer.value;
    c.conv_norm = static_cast<gpr_conv_norm_t>(p.convergence_force_norm.value);
    c.T_anglerot_init = p.T_anglerot_init.value;
    c.num_iter_initrot = p.num_iter_initrot.value;
    c.T_anglerot_gp = p.T_anglerot_gp.value;
    c.num_iter_rot_gp = p.num_iter_rot_gp.value;
    c.initrot_nogp = p.initrot_nogp.value;
    c.step_length = p.param_trans.value[0];
    c.max_step_length = p.param_trans.value[1];
    c.disp_max = p.disp_max.value;
    c.ratio_at_limit = p.ratio_at_limit.value;
    c.es_use_adaptive_threshold = p.es_use_adaptive_threshold.value ? 1 : 0;
    c.es_threshold = p.es_threshold.value;
    c.es_adaptive_A = p.es_adaptive_A.value;
    c.es_adaptive_floor = p.es_adaptive_floor.value;
    c.es_t_min = p.es_t_min.value;
    c.es_delta_explore = p.es_delta_explore.value;
    c.es_half_life = p.es_half_life.value;
    c.num_bigiter = p.num_bigiter.value;
    c.num_iter = p.num_iter.value;
    c.num_bigiter_initloc = p.num_bigiter_initloc.value;
    c.num_bigiter_initparam = p.num_bigiter_initparam.value;
    c.islarge_num_iter = p.islarge_num_iter.value;
    c.eval_image1 = p.eval_image1.value;
    c.divisor_T_dimer_gp = p.divisor_T_dimer_gp.value;
    c.use_prune = p.use_prune.value ? 1 : 0;
    c.start_prune_at = p.start_prune_at.value;
    c.nprune_vals = p.nprune_vals.value;
    c.prune_threshold = p.prune_threshold.value;
    for (int i = 0; i < 9; ++i)
        c.cell[i] = p.cell_dimensions.value[i];
    c.gp_sigma2 = p.gp_sigma2.value;
    c.gp_jitter = p.jitter_sigma2.value;
    c.gp_max_iter = p.max_iter.value;
    c.uncertainty_mode = 0;  // GPR_UQ_MAP, the unflagged gprd arm
    c.variance_accept_tau = 0.0;
    c.variance_accept_tau_relative = 0.0;
    c.use_psis_laplace = 0;
    c.use_psis_deterministic = 1;
    c.use_delta_method = 0;
    c.use_zbl_prior_mean = 0;
    c.use_ff_prior_mean = 0;
    c.report_level = p.report_level.value;
    c.vibrational_stencil = 0;
    return c;
}

// Overlay the C struct onto a block that already holds the gprd defaults.
// sigma2, the method names, the SCG tolerances and the priors are not
// fields of the struct, so they stay on that block.
static void apply_dimer_config(gpr::InputParameters& p,
                               const gpr_dimer_config_t& c)
{
    p.dimer_sep.value = c.dimer_sep;
    p.T_dimer.value = c.T_dimer;
    p.convergence_force_norm.value = c.conv_norm;
    p.T_anglerot_init.value = c.T_anglerot_init;
    p.num_iter_initrot.value = c.num_iter_initrot;
    p.T_anglerot_gp.value = c.T_anglerot_gp;
    p.num_iter_rot_gp.value = c.num_iter_rot_gp;
    p.initrot_nogp.value = c.initrot_nogp;
    p.param_trans.value[0] = c.step_length;
    p.param_trans.value[1] = c.max_step_length;
    p.disp_max.value = c.disp_max;
    p.ratio_at_limit.value = c.ratio_at_limit;
    p.es_use_adaptive_threshold.value = c.es_use_adaptive_threshold != 0;
    p.es_threshold.value = c.es_threshold;
    p.es_adaptive_A.value = c.es_adaptive_A;
    p.es_adaptive_floor.value = c.es_adaptive_floor;
    p.es_t_min.value = c.es_t_min;
    p.es_delta_explore.value = c.es_delta_explore;
    p.es_half_life.value = c.es_half_life;
    p.num_bigiter.value = c.num_bigiter;
    p.num_iter.value = c.num_iter;
    p.num_bigiter_initloc.value = c.num_bigiter_initloc;
    p.num_bigiter_initparam.value = c.num_bigiter_initparam;
    p.islarge_num_iter.value = c.islarge_num_iter;
    p.eval_image1.value = c.eval_image1;
    p.divisor_T_dimer_gp.value = c.divisor_T_dimer_gp;
    p.use_prune.value = c.use_prune != 0;
    p.start_prune_at.value = c.start_prune_at;
    p.nprune_vals.value = c.nprune_vals;
    p.prune_threshold.value = c.prune_threshold;
    for (int i = 0; i < 9; ++i)
        p.cell_dimensions.value[i] = c.cell[i];
    p.gp_sigma2.value = c.gp_sigma2;
    p.jitter_sigma2.value = c.gp_jitter;
    p.max_iter.value = c.gp_max_iter;
    p.report_level.value = c.report_level;
}

gpr_dimer_config_t gpr_dimer_config_defaults(void)
{
    gpr::InputParameters params;
    gpr::applyGprdDimerDefaults(params);
    return dimer_config_from_parameters(params);
}

gpr_neb_config_t gpr_neb_config_defaults(void)
{
    const gpr::neb::GPNEBConfig native;
    gpr_neb_config_t c;
    c.mode = GPR_NEB_GP_OIE;
    c.conv_tol = 0.05; /* eV/A; standard NEB tolerance */
    c.max_outer_iter = 200;
    c.max_inner_iter = 100;
    c.inner_step_size = 0.01;
    c.spring_constant = native.spring_constant;
    c.climbing_image = 1;
    c.ci_activation_tol = native.ci_activation_tol;
    c.n_atoms = 0;
    c.use_idpp = 0;
    c.acquisition = GPR_ACQ_TPE;
    c.ucb_kappa = 1.0;
    c.evals_per_iter = 1;
    c.use_triplet = 0;
    c.seed = 42;
    c.verbose = 1;
    /* Layered-chain defaults match the gprd defaults for callers that provide
     * a GP setup path through the C++ or Python APIs. */
    c.uncertainty_mode = GPR_UQ_MAP;
    c.use_psis_laplace = 0;
    c.use_psis_deterministic = 1;
    c.use_delta_method = 0;
    c.use_zbl_prior_mean = 0;
    c.use_ff_prior_mean = 0;
    c.rff_features = 0;
    c.scalapack_block_size = 0;
    c.scalapack_nprow = 0;
    c.hyperparameter_mode = GPR_HOPT_SCG;
    c.hyperparameter_objective = GPR_HOBJ_NLML;
    c.max_inner_iter_gp = 0;
    c.inner_conv_tol = 1e-3;
    c.trust_metric = GPR_DIST_EMD;
    c.use_adaptive_trust = 0;
    c.trust_radius = 0.5;
    c.trust_adaptive_A = 1.3;
    c.trust_adaptive_floor = 0.25;
    c.trust_t_min = 0.15;
    c.trust_delta_explore = 0.35;
    c.trust_half_life = 50;
    c.trust_ratio_at_limit = 0.4;
    c.lbfgs_max_move = 0.1;
    c.lbfgs_memory = 20;
    c.lbfgs_inverse_curvature = 0.01;
    c.lbfgs_finite_difference = 1e-6;
    c.lbfgs_auto_scale = 1;
    c.lbfgs_angle_reset = 1;
    c.lbfgs_distance_reset = 1;
    c.reparam_period = 0;
    c.reparam_tol = -1.0;
    c.use_ff_prior_mean = 0;
    return c;
}

static gpr::optim::VibrationalStencil vibrational_stencil_from_config(int value)
{
    return gpr::optim::vibrationalStencilFromInt(value);
}

static void apply_local_band_config(const gpr_local_band_config_t& local,
                                    gpr::neb::GPNEBConfig& cfg)
{
    cfg.mode = gpr::neb::NEBMode::GP_LOCAL;
    cfg.gp_local_fraction = local.fraction;
    cfg.gp_local_radius = local.radius;
    cfg.gp_local_window = local.window;
    cfg.gp_local_trust = local.trust;
    cfg.gp_local_inner_max = local.inner_max;
    cfg.gp_local_refit_iters = local.refit_iters;
    cfg.gp_local_inner_tol_factor = local.inner_tol_factor;
    cfg.gp_local_phase = local.phase != 0;
    cfg.gp_local_refit_every = local.refit_every;
    cfg.gp_local_noise = local.noise;
    cfg.gp_local_pair_cutoff = local.pair_cutoff;
    cfg.gp_local_pair_spacing = local.pair_spacing;
    cfg.gp_local_far_trust = local.far_trust;
    cfg.gp_local_far_refresh = local.far_refresh;
    cfg.gp_local_initial_sweep = local.initial_sweep != 0;
    cfg.gp_local_batch = local.batch;
    cfg.gp_local_batch_growth = local.batch_growth;
    cfg.gp_local_batch_max = local.batch_max;
    cfg.gp_local_sweep_images = local.sweep_images;
    cfg.gp_local_jacobi = local.jacobi != 0;
    cfg.gp_local_grow_radius = local.grow_radius;
    cfg.gp_local_safeguard = local.safeguard != 0;
    cfg.gp_local_keep_memory = local.keep_memory != 0;
    cfg.gp_local_residual = local.residual != 0;
    cfg.gp_local_pair_split = local.pair_split;
    cfg.gp_local_pair_tail_refresh = local.pair_tail_refresh;
    cfg.gp_local_cycles = local.cycles;
    cfg.gp_local_sweep = local.sweep != 0;
    if (local.force_stop_certificate != 0) cfg.force_stop_certificate = true;
    if (std::isfinite(local.certificate_step) && local.certificate_step > 0.0)
        cfg.ci_stencil_step = local.certificate_step;
    cfg.vibrational_stencil =
        vibrational_stencil_from_config(local.vibrational_stencil);
}

gpr_local_band_config_t gpr_local_band_config_defaults(void)
{
    const gpr::neb::GPNEBConfig native;
    gpr_local_band_config_t c;
    c.fraction = native.gp_local_fraction;
    c.radius = native.gp_local_radius;
    c.window = native.gp_local_window;
    c.trust = native.gp_local_trust;
    c.inner_max = native.gp_local_inner_max;
    c.refit_iters = native.gp_local_refit_iters;
    c.inner_tol_factor = native.gp_local_inner_tol_factor;
    c.phase = native.gp_local_phase ? 1 : 0;
    c.refit_every = native.gp_local_refit_every;
    c.noise = native.gp_local_noise;
    c.pair_cutoff = native.gp_local_pair_cutoff;
    c.pair_spacing = native.gp_local_pair_spacing;
    c.far_trust = native.gp_local_far_trust;
    c.far_refresh = native.gp_local_far_refresh;
    c.initial_sweep = native.gp_local_initial_sweep ? 1 : 0;
    c.batch = native.gp_local_batch;
    c.batch_growth = native.gp_local_batch_growth;
    c.batch_max = native.gp_local_batch_max;
    c.sweep_images = native.gp_local_sweep_images;
    c.jacobi = native.gp_local_jacobi ? 1 : 0;
    c.grow_radius = native.gp_local_grow_radius;
    c.safeguard = native.gp_local_safeguard ? 1 : 0;
    c.keep_memory = native.gp_local_keep_memory ? 1 : 0;
    c.residual = native.gp_local_residual ? 1 : 0;
    c.pair_split = native.gp_local_pair_split;
    c.pair_tail_refresh = native.gp_local_pair_tail_refresh;
    c.cycles = native.gp_local_cycles;
    c.sweep = native.gp_local_sweep ? 1 : 0;
    c.force_stop_certificate = native.force_stop_certificate ? 1 : 0;
    c.certificate_step = 0.0;
    c.vibrational_stencil = static_cast<int>(native.vibrational_stencil);
    return c;
}

gpr_periodic_band_config_t gpr_periodic_band_config_defaults(void)
{
    const gpr::neb::PeriodicBandDefaults native =
        gpr::neb::PeriodicBandDefaults::make();
    gpr_periodic_band_config_t c;
    c.fmax = native.fmax;
    c.spring_constant = native.spring_constant;
    c.max_move = native.max_move;
    c.steps = native.steps;
    c.climb = native.climb ? 1 : 0;
    c.initial = static_cast<int>(gpr::neb::PeriodicBandInitial::Linear);
    c.seed = native.seed;
    c.verbose = native.verbose ? 1 : 0;
    c.convergence_norm = -1;
    return c;
}

int gpr_neb_request_index_certificate(int enable, double step)
{
    if (!std::isfinite(step) || step < 0.0)
        return fail(GPR_ERR_INVALID_ARG,
                    "certificate step must be finite and non-negative");
    g_neb_request.enable = enable != 0;
    g_neb_request.step = step;
    clear_error();
    return GPR_SUCCESS;
}

int gpr_neb_request_sidpp(int enable)
{
    if (enable != 0 && enable != 1)
        return fail(GPR_ERR_INVALID_ARG,
                    "use_sidpp must be 0 (classic IDPP) or 1 (SIDPP)");
    g_neb_request.use_sidpp = enable;
    clear_error();
    return GPR_SUCCESS;
}

int gpr_neb_request_vibrational_stencil(int mode)
{
    if (mode != 0 && mode != 1 && mode != 2)
        return fail(
            GPR_ERR_INVALID_ARG,
            "vibrational_stencil must be 0 (full), 1 (vibrational), or 2 "
            "(lanczos)");
    g_neb_request.vibrational_stencil = mode;
    clear_error();
    return GPR_SUCCESS;
}

int gpr_neb_request_rgmin_method(const char* name)
{
    rgmin_method_t method = RGMIN_LBFGS;
    if (!funcmin::RgminOpt::methodFromName(name, method))
        return fail(GPR_ERR_INVALID_ARG, "unknown rgmin method");
    g_neb_request.rgmin_method = static_cast<int>(method);
    g_neb_request.rgmin_method_set = true;
    clear_error();
    return GPR_SUCCESS;
}

int gpr_neb_request_restart(const char* path)
{
    if (path == nullptr || path[0] == '\0') {
        g_neb_request.restart.clear();
        g_neb_request.restart_set = false;
        clear_error();
        return GPR_SUCCESS;
    }
    std::error_code error;
    if (!std::filesystem::exists(path, error))
        return fail(GPR_ERR_INVALID_ARG, "restart path does not exist");
    g_neb_request.restart = path;
    g_neb_request.restart_set = true;
    clear_error();
    return GPR_SUCCESS;
}

int gpr_set_tile_threads(int threads)
{
    if (threads < 1)
        return fail(GPR_ERR_INVALID_ARG,
                    "tile thread count must be at least 1");
    gpr::linalg::configureTileThreads(threads);
    clear_error();
    return GPR_SUCCESS;
}

int gpr_tile_threads(void)
{
    return gpr::linalg::tileThreadCount().load(std::memory_order_relaxed);
}

gpr_ocineb_config_t gpr_ocineb_config_defaults(void)
{
    const gpr::neb::OCINEBConfig native;
    gpr_ocineb_config_t c;
    c.use_mmf = 1; /* the native default is 0; this entry point runs bursts */
    c.trigger_force = native.trigger_force;
    c.trigger_factor = native.trigger_factor;
    c.max_steps = native.max_steps;
    c.alignment_cos_tol = native.alignment_cos_tol;
    c.force_tolerance = native.force_tolerance;
    c.dimer_max_phases = native.dimer_max_phases;
    c.dimer_max_inner_iter = native.dimer_max_inner_iter;
    c.dimer_max_rot_iter = native.dimer_max_rot_iter;
    c.dimer_eval_image1 = native.dimer_eval_image1 ? 1 : 0;
    c.perturb_along_tangent = native.perturb_along_tangent;
    c.max_burst_displacement = native.max_burst_displacement;
    return c;
}

gpr_minimize_config_t gpr_minimize_config_defaults(void)
{
    gpr_minimize_config_t c;
    c.trust_radius = 0.1;
    c.conv_tol = 5e-3;
    c.max_iter = 500;
    c.max_oracle_calls = 0;
    c.gp_train_iter = 300;
    c.n_initial_perturb = 4;
    c.perturb_scale = 0.1;
    c.max_move = 0.1;
    c.max_training_points = 0;
    c.fps_history = 0;
    c.jitter_sigma2 = 1e-6;
    c.verbose = 1;
    c.seed = 42;
    return c;
}

int gpr_minimize_request_max_inner_steps(int max_inner_steps)
{
    if (max_inner_steps < 1)
        return fail(GPR_ERR_INVALID_ARG, "max_inner_steps must be at least 1");
    g_minimize_request.max_inner_steps = max_inner_steps;
    clear_error();
    return GPR_SUCCESS;
}

// ======================================================================
// Section 5: Atoms Configuration
// ======================================================================

gpr_atoms_t gpr_atoms_create(const gpr_atoms_config_t* config)
{
    GPR_TRY
    if (!config || config->n_atoms_total <= 0) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "atoms config must have n_atoms_total > 0");
        return nullptr;
    }

    // The coordinate index is a signed int, so 3N has to fit before any
    // allocation or pointer range is formed from it.
    if (config->n_atoms_total > std::numeric_limits<int>::max() / 3) {
        (void)fail(GPR_ERR_SIZE_LIMIT,
                   "3 * n_atoms_total does not fit in the coordinate index");
        return nullptr;
    }

    if (!(config->actdist_fro >= 0.0) || !std::isfinite(config->actdist_fro)) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "actdist_fro must be finite and non-negative");
        return nullptr;
    }

    auto atoms = std::make_unique<gpr_atoms_s>();
    atoms->config = make_atoms_config(config);
    atoms->n_total = config->n_atoms_total;
    atoms->actdist_fro = config->actdist_fro;
    atoms->has_atomic_nrs = config->atomic_nrs != nullptr;

    // Count moving
    atoms->n_moving = 0;
    for (int i = 0; i < config->n_atoms_total; ++i) {
        if (!config->is_frozen || config->is_frozen[i] == 0) atoms->n_moving++;
    }
    atoms->n_pairtypes = atoms->config.n_pt;

    return publish_handle(live_handles().atoms, std::move(atoms));
    GPR_CATCH_NULL
}

void gpr_atoms_destroy(gpr_atoms_t atoms)
{
    GPR_DESTROY("atoms", atoms, atoms);
}

gpr_atoms_t gpr_atoms_create_simple(int n_atoms)
{
    gpr_atoms_config_t cfg = gpr_atoms_simple(n_atoms);
    return gpr_atoms_create(&cfg);
}

int gpr_atoms_n_moving(gpr_atoms_t atoms)
{
    if (!usable_or_null(__func__, "atoms", live_handles().atoms, atoms))
        return 0;
    return atoms->n_moving;
}

int gpr_atoms_n_pairtypes(gpr_atoms_t atoms)
{
    if (!usable_or_null(__func__, "atoms", live_handles().atoms, atoms))
        return 0;
    return atoms->n_pairtypes;
}

// ======================================================================
// Section 6: GP/TP Model
// ======================================================================

static std::unique_ptr<gpr::GaussianProcessRegression> make_model_instance(
    gpr_model_type_t type)
{
    if (type == GPR_MODEL_TP)
        return std::make_unique<gpr::StudentTProcessRegression>();
    return std::make_unique<gpr::GaussianProcessRegression>();
}

gpr_model_t gpr_model_create(gpr_model_type_t type)
{
    GPR_TRY
    auto state = std::make_unique<gpr_model_s>();
    state->type = type;
    state->model = make_model_instance(type);

    return publish_handle(live_handles().models, std::move(state));
    GPR_CATCH_NULL
}

void gpr_model_destroy(gpr_model_t model)
{
    GPR_DESTROY("model", models, model);
}

gpr_model_type_t gpr_model_type(gpr_model_t model)
{
    if (!usable_or_null(__func__, "model", live_handles().models, model))
        return GPR_MODEL_GP;
    return model->type;
}

int gpr_model_init(gpr_model_t model, const gpr_model_config_t* config,
                   gpr_atoms_t atoms)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!config || !atoms) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (!handle_is_live(live_handles().atoms, atoms)) {
        return fail(GPR_ERR_NULL_HANDLE,
                    "gpr_model_init: atoms handle is not live");
    }
    // GPR_OPT_FACTORIZED names no optimizer the library implements: the
    // accepted settings are SCG, INLA and MAP-LBFGS. Selecting it used to
    // yield SCG without saying so.
    if (config->optim_alg != GPR_OPT_SCG) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (config->use_hssvd_backend != GPR_HSSVD_BACKEND_DEFAULT &&
        config->use_hssvd_backend != GPR_HSSVD_BACKEND_HSSVD &&
        config->use_hssvd_backend != GPR_HSSVD_BACKEND_CHOLESKY) {
        return fail(GPR_ERR_INVALID_ARG,
                    "use_hssvd_backend must be GPR_HSSVD_BACKEND_DEFAULT, "
                    "GPR_HSSVD_BACKEND_HSSVD or GPR_HSSVD_BACKEND_CHOLESKY");
    }
    if (!std::isfinite(config->sigma2) ||
        !std::isfinite(config->jitter_sigma2) ||
        !std::isfinite(config->magn_sigma2) ||
        !std::isfinite(config->const_sigma2) ||
        !std::isfinite(config->prior_mu) || !std::isfinite(config->prior_nu) ||
        !std::isfinite(config->prior_s2) || !std::isfinite(config->tol_func) ||
        !std::isfinite(config->tol_sol) ||
        !std::isfinite(config->tp_hyperprior_a) ||
        !std::isfinite(config->tp_hyperprior_b)) {
        return fail(GPR_ERR_INVALID_ARG,
                    "model hyperparameters must be finite");
    }

    gpr::InputParameters params = make_input_params(config);

    // Initialising again reconfigures from the library defaults: the model
    // is rebuilt rather than reused, because a reused one keeps what its
    // fits left behind (length scales, output standardisation, optimizer
    // history), so its next fit would start from there and not from the
    // state a fresh handle has. The old model stays in place on failure.
    auto replacement = make_model_instance(model->type);
    gpr::AtomsConfiguration atoms_config = atoms->config;
    if (atoms->actdist_fro > 0.0 && atoms->n_moving < atoms->n_total &&
        atoms_config.positions.size() == 0) {
        return fail(GPR_ERR_INVALID_ARG,
                    "actdist_fro requires reference positions");
    }
    if (atoms->n_moving < atoms->n_total && atoms_config.positions.size() &&
        atoms->actdist_fro > 0.0) {
        atoms_config =
            search_atoms_config(*atoms, atoms_config.positions.data());
        aux::ProblemSetUp setup;
        setup.activateFrozenAtoms(atoms_config.positions, atoms->actdist_fro,
                                  atoms_config);
    }

    // TP-specific: set hyperprior
    if (model->type == GPR_MODEL_TP) {
        auto* tp =
            dynamic_cast<gpr::StudentTProcessRegression*>(replacement.get());
        if (tp) {
            tp->setHyperpriorParameters(config->tp_hyperprior_a,
                                        config->tp_hyperprior_b);
        }
    }

    replacement->initialize(params, atoms_config);
    replacement->setUseZBLPriorMean(config->use_zbl_prior_mean != 0);
    replacement->setUseFFPriorMean(config->use_ff_prior_mean != 0);
    // DEFAULT and HSSVD both keep the stable basis. CHOLESKY is the only
    // value that turns it off. Re-init must apply DEFAULT too, or a
    // previous Cholesky selection would survive a zeroed config.
    replacement->setHssvdBackend(config->use_hssvd_backend !=
                                 GPR_HSSVD_BACKEND_CHOLESKY);
    model->model = std::move(replacement);
    model->atoms_config = std::move(atoms_config);
    model->training_data = gpr::Observation();
    model->n_coords = 0;
    model->hssvd_backend = config->use_hssvd_backend;
    model->initialized = true;
    model->trained = false;

    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_train(gpr_model_t model, const double* R, const double* E,
                    const double* G, int n_obs, int n_coords)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->initialized) {
        return fail(GPR_ERR_INVALID_ARG,
                    "model not initialized; call gpr_model_init first");
    }
    if (!R || !E || !G || n_obs <= 0 || n_coords <= 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (n_coords != 3 * model->atoms_config.atoms_mov.type.size()) {
        return fail(GPR_ERR_INVALID_ARG,
                    "n_coords must equal three times the moving atom count");
    }

    // Build Observation
    gpr::Observation obs;
    obs.R = Eigen::Map<const gpr::FieldMatrixd>(R, n_obs, n_coords);
    obs.E.resize(n_obs, 1);
    for (int i = 0; i < n_obs; ++i)
        obs.E(i, 0) = E[i];
    obs.G = Eigen::Map<const gpr::FieldMatrixd>(G, n_obs, n_coords);

    gpr_train_phase_reset();
    if (const int finite = refuse_nonfinite_training(R, E, G, n_obs, n_coords))
        return finite;
    SelectedSolver selected;
    selected.apply(model);
    model->model->setHyperparameters(obs, model->atoms_config);
    model->model->optimize(obs);
    model->training_data = std::move(obs);
    model->n_coords = n_coords;
    model->trained = true;
    selected.keep();

    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_fit_iterations(gpr_model_t model)
{
    if (!usable_or_null(__func__, "model", live_handles().models, model) ||
        model->model == nullptr)
        return -1;
    return model->model->lastFitIterations();
}

int gpr_model_fit_restarts(gpr_model_t model, int* out)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->initialized || !out) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    *out = model->model->lastFitRestarts();
    return GPR_SUCCESS;
    GPR_CATCH
}

const char* gpr_model_fit_stop_reason(gpr_model_t model)
{
    if (!usable_or_null(__func__, "model", live_handles().models, model) ||
        model->model == nullptr)
        return "missing";
    const char* reason = model->model->lastFitStopReason();
    return reason != nullptr ? reason : "unset";
}

int gpr_model_fit_kept(gpr_model_t model, int* failed, const char** reason,
                       double* likelihood, double* lengthscales, int capacity)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->initialized || !model->trained || model->model == nullptr)
        return fail(GPR_ERR_NOT_TRAINED,
                    "model not trained; call gpr_model_train first");
    if (!failed || !reason || !likelihood) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    auto& scales =
        model->model->getSexpAtCovarianceFunction().getLengthScaleRef();
    if (capacity != static_cast<int>(scales.size()) ||
        (capacity > 0 && lengthscales == nullptr))
        return fail(GPR_ERR_INVALID_ARG,
                    "length-scale buffer must hold gpr_model_n_lengthscales");
    // The train call already returned success. This read is how a caller
    // sees that the fit kept the scales it held. The flag below is filled
    // once the failure is taken from the model.
    const int saw_failure = model->model->failedOptim() ? 1 : 0;
    *failed = saw_failure;
    const char* stop = model->model->lastFitStopReason();
    *reason = stop != nullptr ? stop : "unset";
    *likelihood = model->model->lastMarginalLikelihood();
    for (Eigen::Index i = 0; i < scales.size(); ++i)
        lengthscales[i] = scales(i);
    return GPR_SUCCESS;
    GPR_CATCH
}

void gpr_train_phase_reset(void)
{
    gpr::PhaseTimers::reset();
    gpr::linalg::teamSolveWallReset();
    gpr::linalg::teamFactorWallReset();
}

void gpr_train_phase_read(double* factor_s, double* solve_s, double* eigen_s,
                          double* kernel_s, double* hessian_s)
{
    const double named_factor = gpr::PhaseTimers::cholesky_seconds;
    const double team_factor = gpr::linalg::teamFactorWallSeconds();
    if (factor_s)
        *factor_s = named_factor > team_factor ? named_factor : team_factor;
    if (solve_s) *solve_s = gpr::linalg::teamSolveWallSeconds();
    if (eigen_s) *eigen_s = gpr::PhaseTimers::eigensolve_seconds;
    if (kernel_s) *kernel_s = gpr::PhaseTimers::assembly_seconds;
    if (hessian_s) *hessian_s = gpr::PhaseTimers::gradient_seconds;
}

void gpr_train_phase_read_leaves(double* setup_s, double* descriptor_s,
                                 double* posterior_s, double* subset_s,
                                 double* objective_s, double* condition_s,
                                 double* cache_s, double* curvature_s,
                                 double* energy_s, double* schedule_s)
{
    if (setup_s) *setup_s = gpr::PhaseTimers::setup_seconds;
    if (descriptor_s) *descriptor_s = gpr::PhaseTimers::descriptor_seconds;
    if (posterior_s) *posterior_s = gpr::PhaseTimers::posterior_seconds;
    if (subset_s) *subset_s = gpr::PhaseTimers::subset_seconds;
    if (objective_s) *objective_s = gpr::PhaseTimers::objective_seconds;
    if (condition_s) *condition_s = gpr::PhaseTimers::condition_seconds;
    if (cache_s) *cache_s = gpr::PhaseTimers::cache_seconds;
    if (curvature_s) *curvature_s = gpr::PhaseTimers::curvature_seconds;
    if (energy_s) *energy_s = gpr::PhaseTimers::energy_seconds;
    if (schedule_s) *schedule_s = gpr::PhaseTimers::schedule_seconds;
}

int gpr_model_update(gpr_model_t model, const double* R_new,
                     const double* E_new, const double* G_new, int n_new,
                     int n_coords)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->trained) {
        return fail(GPR_ERR_NOT_TRAINED,
                    "model not trained; call gpr_model_train first");
    }
    if (!R_new || !E_new || !G_new || n_new <= 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (n_coords != model->n_coords) {
        return fail(GPR_ERR_INVALID_ARG,
                    "n_coords mismatch with initial training");
    }

    // Append to existing training data
    gpr::Observation new_obs;
    new_obs.R = Eigen::Map<const gpr::FieldMatrixd>(R_new, n_new, n_coords);
    new_obs.E.resize(n_new, 1);
    for (int i = 0; i < n_new; ++i)
        new_obs.E(i, 0) = E_new[i];
    new_obs.G = Eigen::Map<const gpr::FieldMatrixd>(G_new, n_new, n_coords);

    gpr::Observation combined = model->training_data;
    combined.append(new_obs);

    // Retrain on the staged copy so a refused update leaves training_data
    // unchanged. A non-finite row is refused before the stored solver changes.
    if (const int finite =
            refuse_nonfinite_training(R_new, E_new, G_new, n_new, n_coords))
        return finite;
    SelectedSolver selected;
    selected.apply(model);
    model->model->setHyperparameters(combined, model->atoms_config);
    model->model->optimize(combined);
    model->training_data = std::move(combined);
    selected.keep();

    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_predict(gpr_model_t model, const double* R_query, double* E_out,
                      double* G_out, int n_coords)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->trained) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!R_query || !E_out || !G_out) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (n_coords != model->n_coords) {
        return fail(GPR_ERR_INVALID_ARG, "n_coords mismatch with training");
    }
    if (!all_finite(R_query, n_coords))
        return fail(GPR_ERR_INVALID_ARG, "query coordinates must be finite");

    gpr::Observation query;
    query.R = Eigen::Map<const gpr::FieldMatrixd>(R_query, 1, n_coords);
    model->model->calculatePotentialDispatched(query);

    if (query.E.size() < 1 || query.G.size() < n_coords)
        return fail(GPR_ERR_INTERNAL, "prediction has the wrong shape");
    if (!std::isfinite(query.E(0, 0)) || !all_finite(query.G.data(), n_coords))
        return fail(GPR_ERR_INTERNAL, "prediction is not finite");
    *E_out = query.E(0, 0);
    std::memcpy(G_out, query.G.data(),
                static_cast<std::size_t>(n_coords) * sizeof(double));

    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_prediction_factors(gpr_model_t model, const double* R_query,
                                 int n_coords, double* energy, double* scale,
                                 double* mean, double* kstar, double* weights,
                                 int capacity, int* order)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->trained || model->model == nullptr)
        return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!R_query || !energy || !scale || !mean || !kstar || !weights || !order)
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (n_coords != model->n_coords || capacity <= 0)
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (!all_finite(R_query, n_coords))
        return fail(GPR_ERR_INVALID_ARG, "query coordinates must be finite");

    gpr::Observation query;
    query.R = Eigen::Map<const gpr::FieldMatrixd>(R_query, 1, n_coords);
    model->model->calculatePotentialDispatched(query);
    if (query.E.size() < 1 || !std::isfinite(query.E(0, 0)))
        return GPR_FAIL(GPR_ERR_INTERNAL);
    *energy = query.E(0, 0);
    Eigen::VectorXd design;
    Eigen::VectorXd coeff;
    if (!model->model->hssvdEnergyDesign(query.R, design, coeff))
        return GPR_FAIL(GPR_ERR_INTERNAL);
    if (design.size() > capacity) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    const int n = static_cast<int>(design.size());
    const double out_scale = model->model->outputScale();
    const double out_mean = model->model->outputMean();
    if (!std::isfinite(out_scale) || !std::isfinite(out_mean))
        return GPR_FAIL(GPR_ERR_INTERNAL);
    *order = n;
    *scale = out_scale;
    *mean = out_mean;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(design(i)) || !std::isfinite(coeff(i)))
            return GPR_FAIL(GPR_ERR_INTERNAL);
        kstar[i] = design(i);
        weights[i] = coeff(i);
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_predict_variance(gpr_model_t model, const double* R_query,
                               double* var_E_out, double* var_G_out,
                               int n_coords)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->trained) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!R_query || !var_E_out || !var_G_out)
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (n_coords != model->n_coords) {
        return fail(GPR_ERR_INVALID_ARG, "n_coords mismatch with training");
    }
    if (!all_finite(R_query, n_coords))
        return fail(GPR_ERR_INVALID_ARG, "query coordinates must be finite");

    gpr::Observation query;
    query.R = Eigen::Map<const gpr::FieldMatrixd>(R_query, 1, n_coords);
    model->model->calculateVarianceDispatched(query);

    if (query.E.size() < 1 || query.G.size() < n_coords)
        return fail(GPR_ERR_INTERNAL, "prediction has the wrong shape");
    if (!std::isfinite(query.E(0, 0)) || !all_finite(query.G.data(), n_coords))
        return fail(GPR_ERR_INTERNAL, "prediction variance is not finite");
    *var_E_out = query.E(0, 0);
    std::memcpy(var_G_out, query.G.data(),
                static_cast<std::size_t>(n_coords) * sizeof(double));

    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_predict_energy_variance_interval(gpr_model_t model,
                                               const double* R_queries,
                                               int n_queries, int n_coords,
                                               double* var_E_lower_out,
                                               double* var_E_upper_out)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->trained || model->model == nullptr)
        return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!R_queries || !var_E_lower_out || !var_E_upper_out || n_queries <= 0)
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (n_coords != model->n_coords) {
        return fail(GPR_ERR_INVALID_ARG, "n_coords mismatch with training");
    }
    const long long n_values = static_cast<long long>(n_queries) * n_coords;
    if (n_values > std::numeric_limits<long>::max() ||
        !all_finite(R_queries, static_cast<long>(n_values)))
        return fail(GPR_ERR_INVALID_ARG, "query coordinates must be finite");

    gpr::Observation query;
    query.R = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                             Eigen::Dynamic, Eigen::RowMajor>>(
        R_queries, n_queries, n_coords);

    Eigen::RowVectorXd lower;
    Eigen::RowVectorXd upper;
    try {
        if (!model->model->tryGateEnergyVarianceInterval(query, lower, upper) ||
            lower.size() != n_queries || upper.size() != n_queries) {
            return fail(GPR_ERR_UNSUPPORTED,
                        "energy variance interval requires an exact-kernel "
                        "HS-SVD MAP model");
        }
    } catch (const std::bad_alloc&) {
        return fail(GPR_ERR_ALLOC, "memory allocation failed");
    } catch (const std::length_error& err) {
        return fail(GPR_ERR_SIZE_LIMIT, err.what());
    } catch (const std::domain_error& err) {
        return fail(GPR_ERR_CHOLESKY, err.what());
    } catch (const std::exception& err) {
        return fail(GPR_ERR_INTERNAL, err.what());
    }
    if (!all_finite(lower.data(), n_queries) ||
        !all_finite(upper.data(), n_queries))
        return fail(GPR_ERR_INTERNAL, "energy variance interval is not finite");
    std::memcpy(var_E_lower_out, lower.data(),
                static_cast<std::size_t>(n_queries) * sizeof(double));
    std::memcpy(var_E_upper_out, upper.data(),
                static_cast<std::size_t>(n_queries) * sizeof(double));
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_predict_full(gpr_model_t model, const double* R_query,
                           double* E_out, double* G_out, double* var_E_out,
                           double* var_G_out, int n_coords)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->trained) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!R_query) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (n_coords != model->n_coords) {
        return fail(GPR_ERR_INVALID_ARG, "n_coords mismatch with training");
    }
    if (!all_finite(R_query, n_coords))
        return fail(GPR_ERR_INVALID_ARG, "query coordinates must be finite");

    // Predict mean
    gpr::Observation query;
    query.R = Eigen::Map<const gpr::FieldMatrixd>(R_query, 1, n_coords);
    model->model->calculatePotentialDispatched(query);

    if ((E_out && query.E.size() < 1) || (G_out && query.G.size() < n_coords))
        return fail(GPR_ERR_INTERNAL, "prediction has the wrong shape");
    if ((E_out && !std::isfinite(query.E(0, 0))) ||
        (G_out && !all_finite(query.G.data(), n_coords)))
        return fail(GPR_ERR_INTERNAL, "prediction is not finite");
    if (E_out) *E_out = query.E(0, 0);
    if (G_out)
        std::memcpy(G_out, query.G.data(),
                    static_cast<std::size_t>(n_coords) * sizeof(double));

    // Predict variance (dispatched: MAP or Laplace mixture)
    gpr::Observation var_query;
    var_query.R = Eigen::Map<const gpr::FieldMatrixd>(R_query, 1, n_coords);
    model->model->calculateVarianceDispatched(var_query);

    if ((var_E_out && var_query.E.size() < 1) ||
        (var_G_out && var_query.G.size() < n_coords))
        return fail(GPR_ERR_INTERNAL, "prediction has the wrong shape");
    if ((var_E_out && !std::isfinite(var_query.E(0, 0))) ||
        (var_G_out && !all_finite(var_query.G.data(), n_coords)))
        return fail(GPR_ERR_INTERNAL, "prediction variance is not finite");
    if (var_E_out) *var_E_out = var_query.E(0, 0);
    if (var_G_out)
        std::memcpy(var_G_out, var_query.G.data(),
                    static_cast<std::size_t>(n_coords) * sizeof(double));

    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_predict_hessian(gpr_model_t model, const double* R_query,
                              double* H_out, int n_coords)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->trained) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!R_query || !H_out || n_coords <= 0)
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (n_coords != model->n_coords) {
        return fail(GPR_ERR_INVALID_ARG, "n_coords mismatch with training");
    }
    // A non-finite query is unsupported for the mean Hessian: the model
    // refuses it before assembly, and the checked callers expect that
    // status rather than an argument error.
    if (!all_finite(R_query, n_coords))
        return fail(GPR_ERR_UNSUPPORTED, "query coordinates must be finite");

    gpr::Observation query;
    query.R = Eigen::Map<const gpr::FieldMatrixd>(R_query, 1, n_coords);
    Eigen::MatrixXd hessian;
    if (!model->model->calculateMeanHessian(query.R, hessian)) {
        return fail(GPR_ERR_UNSUPPORTED,
                    "mean Hessian unavailable for this model");
    }
    if (hessian.rows() != n_coords || hessian.cols() != n_coords)
        return fail(GPR_ERR_INTERNAL, "mean Hessian has the wrong shape");
    const Eigen::MatrixXd symmetric = 0.5 * (hessian + hessian.transpose());
    for (int i = 0; i < n_coords; ++i) {
        for (int j = 0; j < n_coords; ++j) {
            const double value = symmetric(i, j);
            if (!std::isfinite(value))
                return fail(GPR_ERR_INTERNAL, "mean Hessian is not finite");
            H_out[static_cast<std::size_t>(i) * n_coords + j] = value;
        }
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_predict_hessian_action(gpr_model_t model, const double* R_query,
                                     const double* v, double* Hv_out,
                                     int n_coords)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->trained) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!R_query || !v || !Hv_out || n_coords <= 0)
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (n_coords != model->n_coords) {
        return fail(GPR_ERR_INVALID_ARG, "n_coords mismatch with training");
    }
    if (!all_finite(R_query, n_coords) || !all_finite(v, n_coords))
        return fail(GPR_ERR_UNSUPPORTED, "query and direction must be finite");

    gpr::Observation query;
    query.R = Eigen::Map<const gpr::FieldMatrixd>(R_query, 1, n_coords);
    auto action = model->model->prepareMeanHessian(query.R);
    if (!action) {
        return fail(GPR_ERR_UNSUPPORTED,
                    "mean Hessian operator unavailable for this model");
    }
    const Eigen::VectorXd direction =
        Eigen::Map<const Eigen::VectorXd>(v, n_coords);
    Eigen::VectorXd product;
    if (!action(direction, product)) {
        return fail(GPR_ERR_UNSUPPORTED,
                    "mean Hessian action unavailable for this model");
    }
    if (product.size() != n_coords || !all_finite(product.data(), n_coords)) {
        return fail(GPR_ERR_INTERNAL, "mean Hessian action failed");
    }
    Eigen::Map<Eigen::VectorXd>(Hv_out, n_coords) = product;
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_prediction_supported(gpr_model_t model, const double* R_query,
                                   int n_coords, int* supported)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!R_query || !supported || n_coords <= 0)
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (!model->trained || model->model == nullptr ||
        model->training_data.R.rows() == 0) {
        *supported = 0;
        return GPR_SUCCESS;
    }
    if (n_coords != model->n_coords) {
        return fail(GPR_ERR_INVALID_ARG, "n_coords mismatch with training");
    }
    if (!all_finite(R_query, n_coords))
        return fail(GPR_ERR_INVALID_ARG, "query coordinates must be finite");

    const Eigen::VectorXd position =
        Eigen::Map<const Eigen::VectorXd>(R_query, n_coords);
    const bool inside = gpr::neb::detail::imageWithinPredictionKernelSupport(
        position, model->atoms_config, model->training_data,
        model->model->getSexpAtCovarianceFunction());
    *supported = inside ? 1 : 0;
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_predict_batch(gpr_model_t model, const double* R_queries,
                            double* E_out, double* G_out, double* var_E_out,
                            double* var_G_out, int n_queries, int n_coords)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->trained) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!R_queries || !E_out || !G_out || n_queries <= 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (n_coords != model->n_coords) {
        return fail(GPR_ERR_INVALID_ARG, "n_coords mismatch with training");
    }
    const long long n_values = static_cast<long long>(n_queries) * n_coords;
    if (n_values > std::numeric_limits<long>::max() ||
        !all_finite(R_queries, static_cast<long>(n_values)))
        return fail(GPR_ERR_INVALID_ARG, "query coordinates must be finite");

    // One stacked potential evaluates every test point together. Each
    // point keeps the descriptor and force dot it would have alone, and
    // those dots run on the OpenMP team when the measured cost says so.
    // Variance stays one query at a time.
    if (var_E_out == nullptr && var_G_out == nullptr) {
        gpr::Observation stacked;
        stacked.R =
            Eigen::Map<const gpr::FieldMatrixd>(R_queries, n_queries, n_coords);
        model->model->calculatePotentialDispatched(stacked);
        if (stacked.G.rows() != n_queries || stacked.G.cols() != n_coords ||
            stacked.E.size() != static_cast<Eigen::Index>(n_queries) ||
            (stacked.E.rows() != 1 && stacked.E.cols() != 1)) {
            return fail(GPR_ERR_INVALID_ARG, "batch predict shape mismatch");
        }
        for (int q = 0; q < n_queries; ++q) {
            const double energy = stacked.E(q);
            if (!std::isfinite(energy))
                return fail(GPR_ERR_INTERNAL, "prediction is not finite");
            E_out[q] = energy;
        }
        if (!all_finite(stacked.G.data(), static_cast<long>(n_values)))
            return fail(GPR_ERR_INTERNAL, "prediction is not finite");
        const std::size_t nq = static_cast<std::size_t>(n_queries);
        const std::size_t nc = static_cast<std::size_t>(n_coords);
        if (nc != 0 && (nq > std::numeric_limits<std::size_t>::max() / nc ||
                        nq * nc > std::numeric_limits<std::size_t>::max() /
                                      sizeof(double)))
            return fail(GPR_ERR_SIZE_LIMIT, "batch gradient extent overflows");
        std::memcpy(G_out, stacked.G.data(), nq * nc * sizeof(double));
        return GPR_SUCCESS;
    }

    for (int q = 0; q < n_queries; ++q) {
        const std::size_t offset =
            static_cast<std::size_t>(q) * static_cast<std::size_t>(n_coords);
        const double* rq = R_queries + offset;

        gpr::Observation query;
        query.R = Eigen::Map<const gpr::FieldMatrixd>(rq, 1, n_coords);
        model->model->calculatePotentialDispatched(query);

        if (query.E.size() < 1 || query.G.size() < n_coords)
            return fail(GPR_ERR_INTERNAL, "prediction has the wrong shape");
        if (!std::isfinite(query.E(0, 0)) ||
            !all_finite(query.G.data(), n_coords))
            return fail(GPR_ERR_INTERNAL, "prediction is not finite");
        E_out[q] = query.E(0, 0);
        std::memcpy(G_out + offset, query.G.data(),
                    static_cast<std::size_t>(n_coords) * sizeof(double));

        if (var_E_out || var_G_out) {
            gpr::Observation vq;
            vq.R = Eigen::Map<const gpr::FieldMatrixd>(rq, 1, n_coords);
            model->model->calculateVarianceDispatched(vq);

            if ((var_E_out && vq.E.size() < 1) ||
                (var_G_out && vq.G.size() < n_coords))
                return fail(GPR_ERR_INTERNAL, "prediction has the wrong shape");
            if ((var_E_out && !std::isfinite(vq.E(0, 0))) ||
                (var_G_out && !all_finite(vq.G.data(), n_coords)))
                return fail(GPR_ERR_INTERNAL,
                            "prediction variance is not finite");
            if (var_E_out) var_E_out[q] = vq.E(0, 0);
            if (var_G_out)
                std::memcpy(
                    var_G_out + offset, vq.G.data(),
                    static_cast<std::size_t>(n_coords) * sizeof(double));
        }
    }

    return GPR_SUCCESS;
    GPR_CATCH
}

// ----------------------------------------------------------------------
// Extent-checked model entry points (ABI 1.11). Each takes the length of
// every caller buffer in doubles and refuses a call that would read or
// write past it, then runs the unchecked entry point.
// ----------------------------------------------------------------------

// A buffer of `have` doubles that the call reads or writes `need` doubles of.
// A null pointer is left to the unchecked entry point, which rejects it or
// treats it as an absent optional output.
static int check_extent(const char* function, const char* name,
                        const void* buffer, std::size_t have, long long need)
{
    if (buffer == nullptr || need < 0 ||
        have >= static_cast<unsigned long long>(need)) {
        return GPR_SUCCESS;
    }
    try {
        const std::string message = std::string(function) + ": " + name +
                                    " holds " + std::to_string(have) +
                                    " doubles but the call touches " +
                                    std::to_string(need);
        return fail(GPR_ERR_INVALID_ARG, message.c_str());
    } catch (const std::bad_alloc&) {
        return fail(GPR_ERR_ALLOC, "memory allocation failed");
    } catch (...) {
        return fail(GPR_ERR_INTERNAL, "unknown C++ exception");
    }
}

static long long extent_product(int rows, int cols)
{
    return (rows > 0 && cols > 0) ? static_cast<long long>(rows) * cols : -1;
}

// Product of positive counts. A non-positive factor is an empty call (-1,
// which check_extent leaves to the unchecked entry). A product that does not
// fit in signed long long is rejected here: encoding it as -1 would skip the
// extent check and the unchecked entry would overflow a signed multiply.
static int checked_count(const char* function, long long& out,
                         std::initializer_list<long long> factors)
{
    long long acc = 1;
    for (long long factor: factors) {
        if (factor <= 0) {
            out = -1;
            return GPR_SUCCESS;
        }
        if (acc > std::numeric_limits<long long>::max() / factor) {
            try {
                return fail(
                    GPR_ERR_INVALID_ARG,
                    (std::string(function) + ": extent overflows").c_str());
            } catch (const std::bad_alloc&) {
                return fail(GPR_ERR_ALLOC, "memory allocation failed");
            } catch (...) {
                return fail(GPR_ERR_INTERNAL, "unknown C++ exception");
            }
        }
        acc *= factor;
    }
    out = acc;
    return GPR_SUCCESS;
}

#define GPR_CHECKED_COUNT(out, ...)                                            \
    do {                                                                       \
        const int count_status_ = checked_count(__func__, out, {__VA_ARGS__}); \
        if (count_status_ != GPR_SUCCESS) return count_status_;                \
    } while (0)

#define GPR_CHECK_EXTENT_IN(fn, name, buffer, have, need)                      \
    do {                                                                       \
        const int extent_status_ = check_extent(fn, name, buffer, have, need); \
        if (extent_status_ != GPR_SUCCESS) return extent_status_;              \
    } while (0)

#define GPR_CHECK_EXTENT(name, buffer, have, need) \
    GPR_CHECK_EXTENT_IN(__func__, name, buffer, have, need)

int gpr_model_train_checked(gpr_model_t model, const double* R, size_t R_len,
                            const double* E, size_t E_len, const double* G,
                            size_t G_len, int n_obs, int n_coords)
{
    const long long grid = extent_product(n_obs, n_coords);
    GPR_CHECK_EXTENT("R", R, R_len, grid);
    GPR_CHECK_EXTENT("E", E, E_len, n_obs > 0 ? n_obs : -1);
    GPR_CHECK_EXTENT("G", G, G_len, grid);
    return gpr_model_train(model, R, E, G, n_obs, n_coords);
}

int gpr_model_train_marginal_likelihood_checked(
    gpr_model_t model, const double* R, size_t R_len, const double* E,
    size_t E_len, const double* G, size_t G_len, int n_obs, int n_coords,
    gpr_marginal_likelihood_report_t* report, double* lengthscales,
    size_t lengthscales_len)
{
    GPR_TRY
    const long long grid = extent_product(n_obs, n_coords);
    GPR_CHECK_EXTENT("R", R, R_len, grid);
    GPR_CHECK_EXTENT("E", E, E_len, n_obs > 0 ? n_obs : -1);
    GPR_CHECK_EXTENT("G", G, G_len, grid);
    if (const int live = guard_model(__func__, model)) return live;
    if (!R || !E || !G || !model->initialized || model->type != GPR_MODEL_GP ||
        !report || !lengthscales || n_obs <= 0 || n_coords <= 0)
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (n_coords != 3 * model->atoms_config.atoms_mov.type.size())
        return fail(GPR_ERR_INVALID_ARG,
                    "n_coords must equal three times the moving atom count");
    const int n_lengthscales = gpr_model_n_lengthscales(model);
    GPR_CHECK_EXTENT("lengthscales", lengthscales, lengthscales_len,
                     n_lengthscales);

    gpr::Observation observation;
    observation.R = Eigen::Map<const gpr::FieldMatrixd>(R, n_obs, n_coords);
    observation.E.resize(n_obs, 1);
    for (int i = 0; i < n_obs; ++i)
        observation.E(i, 0) = E[i];
    observation.G = Eigen::Map<const gpr::FieldMatrixd>(G, n_obs, n_coords);

    gpr_train_phase_reset();
    if (const int finite = refuse_nonfinite_training(R, E, G, n_obs, n_coords))
        return finite;
    SelectedSolver selected;
    selected.apply(model);
    gpr::GaussianProcessRegression::MarginalLikelihoodReport fitted;
    try {
        model->model->setHyperparameters(observation, model->atoms_config);
        fitted = model->model->optimizeMarginalLikelihood(observation);
    } catch (const std::runtime_error& error) {
        return fail(GPR_ERR_OPTIMIZER, error.what());
    }
    bool finite_parameters = std::isfinite(fitted.objective) &&
                             std::isfinite(fitted.log_determinant) &&
                             std::isfinite(fitted.quadratic) &&
                             std::isfinite(fitted.signal_variance) &&
                             std::isfinite(fitted.noise_variance) &&
                             fitted.length_scales.size() == n_lengthscales;
    for (int i = 0; finite_parameters && i < n_lengthscales; ++i)
        finite_parameters = std::isfinite(fitted.length_scales(i));
    if (!finite_parameters) {
        model->trained = false;
        return fail(GPR_ERR_OPTIMIZER,
                    "marginal-likelihood fit did not return finite parameters");
    }

    report->objective = fitted.objective;
    report->log_determinant = fitted.log_determinant;
    report->quadratic = fitted.quadratic;
    report->signal_variance = fitted.signal_variance;
    report->noise_variance = fitted.noise_variance;
    report->n_lengthscales = n_lengthscales;
    report->optimizer_iterations = fitted.iterations;
    for (int i = 0; i < n_lengthscales; ++i)
        lengthscales[i] = fitted.length_scales(i);
    model->training_data = std::move(observation);
    model->n_coords = n_coords;
    model->trained = true;
    selected.keep();
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_update_checked(gpr_model_t model, const double* R_new,
                             size_t R_len, const double* E_new, size_t E_len,
                             const double* G_new, size_t G_len, int n_new,
                             int n_coords)
{
    const long long grid = extent_product(n_new, n_coords);
    GPR_CHECK_EXTENT("R_new", R_new, R_len, grid);
    GPR_CHECK_EXTENT("E_new", E_new, E_len, n_new > 0 ? n_new : -1);
    GPR_CHECK_EXTENT("G_new", G_new, G_len, grid);
    return gpr_model_update(model, R_new, E_new, G_new, n_new, n_coords);
}

int gpr_model_append_fixed_checked(gpr_model_t model, const double* R_new,
                                   size_t R_len, const double* E_new,
                                   size_t E_len, const double* G_new,
                                   size_t G_len, int n_new, int n_coords)
{
    GPR_TRY
    const long long grid = extent_product(n_new, n_coords);
    GPR_CHECK_EXTENT("R_new", R_new, R_len, grid);
    GPR_CHECK_EXTENT("E_new", E_new, E_len, n_new > 0 ? n_new : -1);
    GPR_CHECK_EXTENT("G_new", G_new, G_len, grid);
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->trained) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!R_new || !E_new || !G_new || n_new <= 0 || n_coords != model->n_coords)
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (const int finite =
            refuse_nonfinite_training(R_new, E_new, G_new, n_new, n_coords))
        return finite;

    gpr::Observation appended;
    appended.R = Eigen::Map<const gpr::FieldMatrixd>(R_new, n_new, n_coords);
    appended.E.resize(n_new, 1);
    for (int i = 0; i < n_new; ++i)
        appended.E(i, 0) = E_new[i];
    appended.G = Eigen::Map<const gpr::FieldMatrixd>(G_new, n_new, n_coords);
    gpr::Observation combined = model->training_data;
    combined.append(appended);
    if (!model->model->appendFixedHyperparameters(combined))
        return fail(GPR_ERR_UNSUPPORTED,
                    "posterior cannot append to its existing Cholesky factor");
    model->training_data = std::move(combined);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_calibrate_forces_checked(gpr_model_t model,
                                       const double* R_holdout, size_t R_len,
                                       const double* G_true, size_t G_len,
                                       int n_holdout, int n_coords,
                                       double nominal_probability,
                                       gpr_calibration_report_t* report)
{
    GPR_TRY
    const long long grid = extent_product(n_holdout, n_coords);
    GPR_CHECK_EXTENT("R_holdout", R_holdout, R_len, grid);
    GPR_CHECK_EXTENT("G_true", G_true, G_len, grid);
    if (const int live = guard_model(__func__, model)) return live;
    if (model->type != GPR_MODEL_GP)
        return fail(GPR_ERR_INVALID_ARG,
                    "Gaussian calibration requires a GP model");
    if (!model->trained) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!R_holdout || !G_true || !report || n_holdout <= 0 ||
        n_coords != model->n_coords ||
        !(nominal_probability > 0.0 && nominal_probability < 1.0) ||
        !std::isfinite(nominal_probability))
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (grid <= 0 || grid > std::numeric_limits<long>::max() ||
        !all_finite(R_holdout, static_cast<long>(grid)) ||
        !all_finite(G_true, static_cast<long>(grid)))
        return fail(GPR_ERR_INVALID_ARG,
                    "holdout coordinates and gradients must be finite");

    gpr::Observation held_out;
    held_out.R =
        Eigen::Map<const gpr::FieldMatrixd>(R_holdout, n_holdout, n_coords);
    held_out.G =
        Eigen::Map<const gpr::FieldMatrixd>(G_true, n_holdout, n_coords);
    const auto calibration =
        model->model->calibrateHeldOutForces(held_out, nominal_probability);
    if (!std::isfinite(calibration.nominal_probability) ||
        !std::isfinite(calibration.empirical_coverage) ||
        !std::isfinite(calibration.calibrated_coverage) ||
        !std::isfinite(calibration.posterior_variance_scale) ||
        !std::isfinite(calibration.calibration_scale) ||
        !std::isfinite(calibration.mean_standardized_residual) ||
        !std::isfinite(calibration.rms_standardized_residual) ||
        !std::isfinite(calibration.mean_log_predictive_density))
        return fail(GPR_ERR_INTERNAL, "calibration result is not finite");
    report->components = calibration.components;
    report->nominal_probability = calibration.nominal_probability;
    report->empirical_coverage = calibration.empirical_coverage;
    report->calibrated_coverage = calibration.calibrated_coverage;
    report->posterior_variance_scale = calibration.posterior_variance_scale;
    report->calibration_scale = calibration.calibration_scale;
    report->mean_standardized_residual = calibration.mean_standardized_residual;
    report->rms_standardized_residual = calibration.rms_standardized_residual;
    report->mean_log_predictive_density =
        calibration.mean_log_predictive_density;
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_calibrate_loo_checked(gpr_model_t model,
                                    double nominal_probability,
                                    gpr_calibration_report_t* report)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (model->type != GPR_MODEL_GP)
        return fail(GPR_ERR_INVALID_ARG,
                    "Gaussian calibration requires a GP model");
    if (!report || !(nominal_probability > 0.0 && nominal_probability < 1.0) ||
        !std::isfinite(nominal_probability))
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (!model->trained || model->model == nullptr)
        return fail(GPR_ERR_NOT_TRAINED,
                    "model not trained; call gpr_model_train first");

    const auto calibration =
        model->model->calibrateLeaveOneOut(nominal_probability);
    if (!std::isfinite(calibration.nominal_probability) ||
        !std::isfinite(calibration.empirical_coverage) ||
        !std::isfinite(calibration.calibrated_coverage) ||
        !std::isfinite(calibration.calibration_scale) ||
        !std::isfinite(calibration.mean_standardized_residual) ||
        !std::isfinite(calibration.rms_standardized_residual) ||
        !std::isfinite(calibration.mean_log_predictive_density))
        return fail(GPR_ERR_INTERNAL, "calibration result is not finite");
    report->components = calibration.components;
    report->nominal_probability = calibration.nominal_probability;
    report->empirical_coverage = calibration.empirical_coverage;
    report->calibrated_coverage = calibration.calibrated_coverage;
    report->posterior_variance_scale = 1.0;
    report->calibration_scale = calibration.calibration_scale;
    report->mean_standardized_residual = calibration.mean_standardized_residual;
    report->rms_standardized_residual = calibration.rms_standardized_residual;
    report->mean_log_predictive_density =
        calibration.mean_log_predictive_density;
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_predict_checked(gpr_model_t model, const double* R_query,
                              size_t R_len, double* E_out, double* G_out,
                              size_t G_len, int n_coords)
{
    GPR_CHECK_EXTENT("R_query", R_query, R_len, n_coords > 0 ? n_coords : -1);
    GPR_CHECK_EXTENT("G_out", G_out, G_len, n_coords > 0 ? n_coords : -1);
    return gpr_model_predict(model, R_query, E_out, G_out, n_coords);
}

int gpr_model_predict_variance_checked(gpr_model_t model, const double* R_query,
                                       size_t R_len, double* var_E_out,
                                       double* var_G_out, size_t var_G_len,
                                       int n_coords)
{
    GPR_CHECK_EXTENT("R_query", R_query, R_len, n_coords > 0 ? n_coords : -1);
    GPR_CHECK_EXTENT("var_G_out", var_G_out, var_G_len,
                     n_coords > 0 ? n_coords : -1);
    return gpr_model_predict_variance(model, R_query, var_E_out, var_G_out,
                                      n_coords);
}

int gpr_model_predict_full_checked(gpr_model_t model, const double* R_query,
                                   size_t R_len, double* E_out, double* G_out,
                                   size_t G_len, double* var_E_out,
                                   double* var_G_out, size_t var_G_len,
                                   int n_coords)
{
    GPR_CHECK_EXTENT("R_query", R_query, R_len, n_coords > 0 ? n_coords : -1);
    GPR_CHECK_EXTENT("G_out", G_out, G_len, n_coords > 0 ? n_coords : -1);
    GPR_CHECK_EXTENT("var_G_out", var_G_out, var_G_len,
                     n_coords > 0 ? n_coords : -1);
    return gpr_model_predict_full(model, R_query, E_out, G_out, var_E_out,
                                  var_G_out, n_coords);
}

int gpr_model_predict_batch_checked(gpr_model_t model, const double* R_queries,
                                    size_t R_len, double* E_out, size_t E_len,
                                    double* G_out, size_t G_len,
                                    double* var_E_out, size_t var_E_len,
                                    double* var_G_out, size_t var_G_len,
                                    int n_queries, int n_coords)
{
    const long long grid = extent_product(n_queries, n_coords);
    const long long rows = n_queries > 0 ? n_queries : -1;
    GPR_CHECK_EXTENT("R_queries", R_queries, R_len, grid);
    GPR_CHECK_EXTENT("E_out", E_out, E_len, rows);
    GPR_CHECK_EXTENT("G_out", G_out, G_len, grid);
    GPR_CHECK_EXTENT("var_E_out", var_E_out, var_E_len, rows);
    GPR_CHECK_EXTENT("var_G_out", var_G_out, var_G_len, grid);
    return gpr_model_predict_batch(model, R_queries, E_out, G_out, var_E_out,
                                   var_G_out, n_queries, n_coords);
}

int gpr_model_predict_hessian_checked(gpr_model_t model, const double* R_query,
                                      size_t R_len, double* H_out, size_t H_len,
                                      int n_coords)
{
    const long long extent = n_coords > 0 ? n_coords : -1;
    const long long grid = extent_product(n_coords, n_coords);
    GPR_CHECK_EXTENT("R_query", R_query, R_len, extent);
    GPR_CHECK_EXTENT("H_out", H_out, H_len, grid);
    return gpr_model_predict_hessian(model, R_query, H_out, n_coords);
}

int gpr_model_predict_hessian_action_checked(gpr_model_t model,
                                             const double* R_query,
                                             size_t R_len, const double* v,
                                             size_t v_len, double* Hv_out,
                                             size_t Hv_len, int n_coords)
{
    const long long extent = n_coords > 0 ? n_coords : -1;
    GPR_CHECK_EXTENT("R_query", R_query, R_len, extent);
    GPR_CHECK_EXTENT("v", v, v_len, extent);
    GPR_CHECK_EXTENT("Hv_out", Hv_out, Hv_len, extent);
    return gpr_model_predict_hessian_action(model, R_query, v, Hv_out,
                                            n_coords);
}

int gpr_model_prediction_supported_checked(gpr_model_t model,
                                           const double* R_query, size_t R_len,
                                           int n_coords, int* supported)
{
    GPR_CHECK_EXTENT("R_query", R_query, R_len, n_coords > 0 ? n_coords : -1);
    return gpr_model_prediction_supported(model, R_query, n_coords, supported);
}

int gpr_model_predict_energy_variance_interval_checked(
    gpr_model_t model, const double* R_queries, size_t R_len, int n_queries,
    int n_coords, double* var_E_lower_out, size_t var_E_lower_len,
    double* var_E_upper_out, size_t var_E_upper_len)
{
    const long long grid = extent_product(n_queries, n_coords);
    const long long rows = n_queries > 0 ? n_queries : -1;
    GPR_CHECK_EXTENT("R_queries", R_queries, R_len, grid);
    GPR_CHECK_EXTENT("var_E_lower_out", var_E_lower_out, var_E_lower_len, rows);
    GPR_CHECK_EXTENT("var_E_upper_out", var_E_upper_out, var_E_upper_len, rows);
    return gpr_model_predict_energy_variance_interval(
        model, R_queries, n_queries, n_coords, var_E_lower_out,
        var_E_upper_out);
}

int gpr_model_get_noise_floor_report(gpr_model_t model,
                                     gpr_noise_floor_report_t* out)
{
    GPR_TRY
    if (!model) return GPR_FAIL(GPR_ERR_NULL_HANDLE);
    if (!model->trained || model->model == nullptr)
        return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!out) return GPR_FAIL(GPR_ERR_INVALID_ARG);

    gpr::BorderedNoiseReport noise;
    try {
        if (!model->model->tryBorderedNoiseReport(noise)) {
            return fail(GPR_ERR_UNSUPPORTED,
                        "noise floor report requires an exact-kernel "
                        "HS-SVD MAP model");
        }
    } catch (const std::runtime_error& err) {
        return fail(GPR_ERR_CHOLESKY, err.what());
    }
    out->sigma2_requested = noise.requested;
    out->sigma2_floored = noise.floored;
    out->certificate_gap = noise.certificate_gap;
    out->sigma2_interval = noise.interval;
    out->floor_active = noise.floor_active ? 1 : 0;
    out->certified = noise.certified ? 1 : 0;
    return GPR_SUCCESS;
    GPR_CATCH
}

// ======================================================================
// Section 6b: Scalar GP and Bayesian Quadrature
// ======================================================================

static gpr::bo::BayesianQuadratureKernel bq_kernel(gpr_bq_kernel_t kernel)
{
    using CppKernel = gpr::bo::BayesianQuadratureKernel;
    switch (kernel) {
        case GPR_BQ_KERNEL_SE:
            return CppKernel::SquaredExponential;
        case GPR_BQ_KERNEL_MATERN32_PRODUCT:
            return CppKernel::Matern32Product;
        case GPR_BQ_KERNEL_MATERN52_PRODUCT:
            return CppKernel::Matern52Product;
        case GPR_BQ_KERNEL_MATERN32_ISOTROPIC:
            return CppKernel::Matern32Isotropic;
        case GPR_BQ_KERNEL_MATERN52_ISOTROPIC:
            return CppKernel::Matern52Isotropic;
    }
    throw std::invalid_argument("unknown Bayesian quadrature kernel");
}

static gpr::bo::BayesianQuadratureHyperMode bq_hyper_mode(
    gpr_bq_hyper_mode_t mode)
{
    using CppMode = gpr::bo::BayesianQuadratureHyperMode;
    switch (mode) {
        case GPR_BQ_HYPER_FIXED:
            return CppMode::Fixed;
        case GPR_BQ_HYPER_ML:
            return CppMode::MarginalLikelihood;
        case GPR_BQ_HYPER_MAP:
            return CppMode::Map;
        case GPR_BQ_HYPER_TP_MARGINAL:
            return CppMode::TpMarginal;
        case GPR_BQ_HYPER_MARGINALIZED:
            return CppMode::Marginalized;
    }
    throw std::invalid_argument(
        "unknown Bayesian quadrature hyperparameter mode");
}

static gpr::bo::BayesianQuadratureConfig bq_config(
    const gpr_bq_config_t& source)
{
    gpr::bo::BayesianQuadratureConfig result;
    result.dimension = source.dimension;
    result.kernel = bq_kernel(source.kernel);
    result.ard = source.ard != 0;
    result.hyper_mode = bq_hyper_mode(source.hyper_mode);
    result.magn_sigma2 = source.magn_sigma2;
    result.lengthscale = source.lengthscale;
    result.extra_sigma2 = source.extra_sigma2;
    result.optimize_extra_sigma2 = source.optimize_extra_sigma2 != 0;
    result.jitter_sigma2 = source.jitter_sigma2;
    result.kappa_max = source.kappa_max;
    result.use_prior_mean = source.use_prior_mean != 0;
    result.ls_prior_mu = source.ls_prior_mu;
    result.ls_prior_s2 = source.ls_prior_s2;
    result.ls_prior_nu = source.ls_prior_nu;
    result.tp_hyperprior_a = source.tp_hyperprior_a;
    result.tp_hyperprior_b = source.tp_hyperprior_b;
    result.quad_nodes = source.quad_nodes;
    result.gl_max_panels = source.gl_max_panels;
    result.max_iter = source.max_iter;
    result.tol_func = source.tol_func;
    result.tol_sol = source.tol_sol;
    result.report_level = source.report_level;
    result.interpolate_candidate_noise =
        source.interpolate_candidate_noise != 0;
    return result;
}

static Eigen::MatrixXd bq_matrix(const double* values, int rows, int columns)
{
    using RowMajorMatrix =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    return Eigen::Map<const RowMajorMatrix>(values, rows, columns);
}

// Row-major output through Eigen's index type: the product of two ints can
// exceed INT_MAX for a large output, the product of two Eigen::Index cannot.
static Eigen::Map<
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
bq_row_major_view(double* values, int rows, int columns)
{
    return {values, static_cast<Eigen::Index>(rows),
            static_cast<Eigen::Index>(columns)};
}

static void bq_copy_calibration(
    const gpr::bo::BayesianQuadratureCalibration& source,
    gpr_calibration_report_t& target)
{
    target.components = source.z_scores.size();
    target.nominal_probability = source.nominal_probability;
    target.empirical_coverage = source.empirical_coverage;
    target.calibrated_coverage = source.calibrated_coverage;
    target.posterior_variance_scale = 1.0;
    target.calibration_scale = source.calibration_scale;
    target.mean_standardized_residual = source.mean_standardized_residual;
    target.rms_standardized_residual = source.rms_standardized_residual;
    target.mean_log_predictive_density = source.mean_log_predictive_density;
}

gpr_bq_config_t gpr_bq_config_defaults(void)
{
    gpr_bq_config_t config{};
    config.dimension = 1;
    config.kernel = GPR_BQ_KERNEL_SE;
    config.ard = 0;
    config.hyper_mode = GPR_BQ_HYPER_MARGINALIZED;
    config.magn_sigma2 = 0.0;
    config.lengthscale = 0.0;
    config.extra_sigma2 = 0.0;
    config.optimize_extra_sigma2 = 0;
    config.jitter_sigma2 = 1e-12;
    config.kappa_max = 0.0;
    config.use_prior_mean = 1;
    config.ls_prior_mu = 0.0;
    config.ls_prior_s2 = 1.0;
    config.ls_prior_nu = 4.0;
    config.tp_hyperprior_a = 2.0;
    config.tp_hyperprior_b = 0.0;
    config.quad_nodes = 0;
    config.gl_max_panels = 0;
    config.max_iter = 200;
    config.tol_func = 1e-6;
    config.tol_sol = 1e-6;
    config.report_level = 0;
    config.interpolate_candidate_noise = 0;
    return config;
}

gpr_bq_t gpr_bq_create(const gpr_bq_config_t* config)
{
    GPR_TRY
    const gpr_bq_config_t defaults = gpr_bq_config_defaults();
    auto result = std::make_unique<gpr_bq_s>();
    try {
        result->model = std::make_unique<gpr::bo::BayesianQuadratureModel>(
            bq_config(config != nullptr ? *config : defaults));
    } catch (const std::domain_error& error) {
        fail(GPR_ERR_UNSUPPORTED, error.what());
        return nullptr;
    }
    return publish_handle(live_handles().bq, std::move(result));
    GPR_CATCH_NULL
}

void gpr_bq_destroy(gpr_bq_t bq)
{
    clear_non_oracle_error();
    if (!bq) return;
    destroy_retired(__func__, "bq", bq, retire_handle(live_handles().bq, bq));
}

int gpr_bq_reset(gpr_bq_t bq, const gpr_bq_config_t* config)
{
    GPR_TRY
    if (const int live = guard_bq(__func__, bq)) return live;
    const gpr_bq_config_t defaults = gpr_bq_config_defaults();
    try {
        bq->model->reset(bq_config(config != nullptr ? *config : defaults));
    } catch (const std::domain_error& error) {
        return fail(GPR_ERR_UNSUPPORTED, error.what());
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_dimension(gpr_bq_t bq)
{
    if (!usable_or_null(__func__, "bq", live_handles().bq, bq)) return 0;
    return bq->model->dimension();
}

int gpr_bq_n_observations(gpr_bq_t bq)
{
    if (!usable_or_null(__func__, "bq", live_handles().bq, bq)) return 0;
    return bq->model->observationCount();
}

int gpr_bq_n_lengthscales(gpr_bq_t bq)
{
    if (!usable_or_null(__func__, "bq", live_handles().bq, bq)) return 0;
    return bq->model->lengthscaleCount();
}

int gpr_bq_train_checked(gpr_bq_t bq, const double* X, size_t X_len,
                         const double* y, size_t y_len, const double* noise_var,
                         size_t noise_var_len, int n_obs, int n_dims)
{
    GPR_TRY
    const long long grid = extent_product(n_obs, n_dims);
    GPR_CHECK_EXTENT("X", X, X_len, grid);
    GPR_CHECK_EXTENT("y", y, y_len, n_obs > 0 ? n_obs : -1);
    if (noise_var != nullptr) {
        GPR_CHECK_EXTENT("noise_var", noise_var, noise_var_len,
                         n_obs > 0 ? n_obs : -1);
    } else if (noise_var_len != 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!X || !y || n_obs <= 0 || n_dims != bq->model->dimension() ||
        !all_finite(X, grid) || !all_finite(y, n_obs)) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    Eigen::VectorXd noise = Eigen::VectorXd::Zero(n_obs);
    if (noise_var != nullptr) {
        noise = Eigen::Map<const Eigen::VectorXd>(noise_var, n_obs);
        if (!noise.allFinite() || (noise.array() < 0.0).any()) {
            return GPR_FAIL(GPR_ERR_INVALID_ARG);
        }
    }
    bq->model->train(bq_matrix(X, n_obs, n_dims),
                     Eigen::Map<const Eigen::VectorXd>(y, n_obs), noise);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_train_bounded_checked(gpr_bq_t bq, const double* X, size_t X_len,
                                 const double* y, size_t y_len,
                                 const double* noise_var, size_t noise_var_len,
                                 const double* lower, size_t lower_len,
                                 const double* upper, size_t upper_len,
                                 int n_obs, int n_dims)
{
    GPR_TRY
    const long long grid = extent_product(n_obs, n_dims);
    GPR_CHECK_EXTENT("X", X, X_len, grid);
    GPR_CHECK_EXTENT("y", y, y_len, n_obs > 0 ? n_obs : -1);
    GPR_CHECK_EXTENT("lower", lower, lower_len, n_dims > 0 ? n_dims : -1);
    GPR_CHECK_EXTENT("upper", upper, upper_len, n_dims > 0 ? n_dims : -1);
    if (noise_var != nullptr) {
        GPR_CHECK_EXTENT("noise_var", noise_var, noise_var_len,
                         n_obs > 0 ? n_obs : -1);
    } else if (noise_var_len != 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!X || !y || !lower || !upper || n_obs <= 0 ||
        n_dims != bq->model->dimension() || !all_finite(X, grid) ||
        !all_finite(y, n_obs) || !all_finite(lower, n_dims) ||
        !all_finite(upper, n_dims)) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    Eigen::VectorXd noise = Eigen::VectorXd::Zero(n_obs);
    if (noise_var != nullptr) {
        noise = Eigen::Map<const Eigen::VectorXd>(noise_var, n_obs);
        if (!noise.allFinite() || (noise.array() < 0.0).any()) {
            return GPR_FAIL(GPR_ERR_INVALID_ARG);
        }
    }
    bq->model->train(bq_matrix(X, n_obs, n_dims),
                     Eigen::Map<const Eigen::VectorXd>(y, n_obs), noise,
                     Eigen::Map<const Eigen::VectorXd>(lower, n_dims),
                     Eigen::Map<const Eigen::VectorXd>(upper, n_dims));
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_append_checked(gpr_bq_t bq, const double* X_new, size_t X_len,
                          const double* y_new, size_t y_len,
                          const double* noise_var_new, size_t noise_var_len,
                          int n_new, int n_dims, int refit)
{
    GPR_TRY
    const long long grid = extent_product(n_new, n_dims);
    GPR_CHECK_EXTENT("X_new", X_new, X_len, grid);
    GPR_CHECK_EXTENT("y_new", y_new, y_len, n_new > 0 ? n_new : -1);
    if (noise_var_new != nullptr) {
        GPR_CHECK_EXTENT("noise_var_new", noise_var_new, noise_var_len,
                         n_new > 0 ? n_new : -1);
    } else if (noise_var_len != 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!bq->model->trained()) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!X_new || !y_new || n_new <= 0 || n_dims != bq->model->dimension() ||
        !all_finite(X_new, grid) || !all_finite(y_new, n_new)) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    Eigen::VectorXd noise = Eigen::VectorXd::Zero(n_new);
    if (noise_var_new != nullptr) {
        noise = Eigen::Map<const Eigen::VectorXd>(noise_var_new, n_new);
        if (!noise.allFinite() || (noise.array() < 0.0).any()) {
            return GPR_FAIL(GPR_ERR_INVALID_ARG);
        }
    }
    bq->model->append(bq_matrix(X_new, n_new, n_dims),
                      Eigen::Map<const Eigen::VectorXd>(y_new, n_new), noise,
                      refit != 0);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_fit_hyperparameters_checked(gpr_bq_t bq, gpr_bq_hyper_mode_t mode,
                                       gpr_bq_fit_report_t* report,
                                       double* lengthscales_out,
                                       size_t lengthscales_len)
{
    GPR_TRY
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!bq->model->trained()) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    const int count = bq->model->lengthscaleCount();
    if (lengthscales_out != nullptr) {
        GPR_CHECK_EXTENT("lengthscales_out", lengthscales_out, lengthscales_len,
                         count);
    } else if (lengthscales_len != 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    const gpr::bo::BayesianQuadratureFitReport fitted =
        bq->model->fitHyperparameters(bq_hyper_mode(mode));
    const Eigen::VectorXd lengthscales = bq->model->lengthscales();
    if (report != nullptr) {
        report->objective = fitted.objective;
        report->log_determinant = fitted.log_determinant;
        report->quadratic = fitted.quadratic;
        report->signal_variance = fitted.signal_variance;
        report->noise_variance = fitted.noise_variance;
        report->n_lengthscales = count;
        report->optimizer_iterations = fitted.optimizer_iterations;
        report->failed_trials = fitted.failed_trials;
    }
    if (lengthscales_out != nullptr) {
        std::copy(lengthscales.data(), lengthscales.data() + count,
                  lengthscales_out);
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_get_lengthscales_checked(gpr_bq_t bq, double* out, size_t out_len)
{
    GPR_TRY
    if (const int live = guard_bq(__func__, bq)) return live;
    const int count = bq->model->lengthscaleCount();
    GPR_CHECK_EXTENT("out", out, out_len, count);
    if (!out) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    const Eigen::VectorXd values = bq->model->lengthscales();
    std::copy(values.data(), values.data() + count, out);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_set_lengthscales_checked(gpr_bq_t bq, const double* values,
                                    size_t values_len)
{
    GPR_TRY
    if (const int live = guard_bq(__func__, bq)) return live;
    const int count = bq->model->lengthscaleCount();
    GPR_CHECK_EXTENT("values", values, values_len, count);
    if (!values || values_len != static_cast<size_t>(count)) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    bq->model->setLengthscales(
        Eigen::Map<const Eigen::VectorXd>(values, count));
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_get_magn_sigma2(gpr_bq_t bq, double* out)
{
    GPR_TRY
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!out) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    *out = bq->model->signalVariance();
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_set_magn_sigma2(gpr_bq_t bq, double value)
{
    GPR_TRY
    if (const int live = guard_bq(__func__, bq)) return live;
    bq->model->setSignalVariance(value);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_get_extra_sigma2(gpr_bq_t bq, double* out)
{
    GPR_TRY
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!out) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    *out = bq->model->extraNoiseVariance();
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_set_extra_sigma2(gpr_bq_t bq, double value)
{
    GPR_TRY
    if (const int live = guard_bq(__func__, bq)) return live;
    bq->model->setExtraNoiseVariance(value);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_predict_batch_checked(gpr_bq_t bq, const double* X_queries,
                                 size_t X_len, double* mean_out,
                                 size_t mean_len, double* var_out,
                                 size_t var_len, int n_queries, int n_dims)
{
    GPR_TRY
    const long long grid = extent_product(n_queries, n_dims);
    GPR_CHECK_EXTENT("X_queries", X_queries, X_len, grid);
    GPR_CHECK_EXTENT("mean_out", mean_out, mean_len,
                     n_queries > 0 ? n_queries : -1);
    if (var_out != nullptr) {
        GPR_CHECK_EXTENT("var_out", var_out, var_len,
                         n_queries > 0 ? n_queries : -1);
    } else if (var_len != 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!bq->model->trained()) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!X_queries || !mean_out || n_queries <= 0 ||
        n_dims != bq->model->dimension() || !all_finite(X_queries, grid)) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    Eigen::VectorXd means;
    Eigen::VectorXd variances;
    bq->model->predict(bq_matrix(X_queries, n_queries, n_dims), means,
                       var_out != nullptr ? &variances : nullptr);
    std::copy(means.data(), means.data() + n_queries, mean_out);
    if (var_out != nullptr) {
        std::copy(variances.data(), variances.data() + n_queries, var_out);
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_kernel_mean_checked(gpr_bq_t bq, const double* lower,
                               size_t lower_len, const double* upper,
                               size_t upper_len, const double* X, size_t X_len,
                               int n_points, int n_dims, double* z_out,
                               size_t z_len)
{
    GPR_TRY
    const long long grid = extent_product(n_points, n_dims);
    GPR_CHECK_EXTENT("lower", lower, lower_len, n_dims > 0 ? n_dims : -1);
    GPR_CHECK_EXTENT("upper", upper, upper_len, n_dims > 0 ? n_dims : -1);
    if (X != nullptr) GPR_CHECK_EXTENT("X", X, X_len, grid);
    GPR_CHECK_EXTENT("z_out", z_out, z_len, n_points > 0 ? n_points : -1);
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!bq->model->trained() &&
        (!(bq->model->signalVariance() > 0.0) ||
         (bq->model->lengthscales().array() <= 0.0).any())) {
        return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    }
    if (!lower || !upper || !z_out || n_dims != bq->model->dimension() ||
        n_points <= 0 || !all_finite(lower, n_dims) ||
        !all_finite(upper, n_dims)) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (X == nullptr &&
        (X_len != 0 || n_points != bq->model->observationCount())) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    Eigen::MatrixXd explicit_points;
    const Eigen::MatrixXd* points = nullptr;
    if (X != nullptr) {
        if (!all_finite(X, grid)) return GPR_FAIL(GPR_ERR_INVALID_ARG);
        explicit_points = bq_matrix(X, n_points, n_dims);
        points = &explicit_points;
    }
    const Eigen::VectorXd result = bq->model->kernelMean(
        Eigen::Map<const Eigen::VectorXd>(lower, n_dims),
        Eigen::Map<const Eigen::VectorXd>(upper, n_dims), points);
    std::copy(result.data(), result.data() + n_points, z_out);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_kernel_double_integral_checked(gpr_bq_t bq, const double* lower,
                                          size_t lower_len, const double* upper,
                                          size_t upper_len, int n_dims,
                                          double* omega_out)
{
    GPR_TRY
    GPR_CHECK_EXTENT("lower", lower, lower_len, n_dims > 0 ? n_dims : -1);
    GPR_CHECK_EXTENT("upper", upper, upper_len, n_dims > 0 ? n_dims : -1);
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!bq->model->trained() &&
        (!(bq->model->signalVariance() > 0.0) ||
         (bq->model->lengthscales().array() <= 0.0).any())) {
        return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    }
    if (!lower || !upper || !omega_out || n_dims != bq->model->dimension()) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    const double result = bq->model->kernelDoubleIntegral(
        Eigen::Map<const Eigen::VectorXd>(lower, n_dims),
        Eigen::Map<const Eigen::VectorXd>(upper, n_dims));
    *omega_out = result;
    return GPR_SUCCESS;
    GPR_CATCH
}

static int bq_integrate_report(const char* function, gpr_bq_t bq,
                               const double* lower, size_t lower_len,
                               const double* upper, size_t upper_len,
                               int n_dims, gpr_bq_integral_report_t* report)
{
    if (const int live = guard_bq(function, bq)) return live;
    if (!bq->model->trained()) return fail_in(function, GPR_ERR_NOT_TRAINED);
    GPR_CHECK_EXTENT_IN(function, "lower", lower, lower_len,
                        n_dims > 0 ? n_dims : -1);
    GPR_CHECK_EXTENT_IN(function, "upper", upper, upper_len,
                        n_dims > 0 ? n_dims : -1);
    if (!lower || !upper || !report || n_dims != bq->model->dimension()) {
        return fail_in(function, GPR_ERR_INVALID_ARG);
    }
    const auto source = bq->model->integrateReport(
        Eigen::Map<const Eigen::VectorXd>(lower, n_dims),
        Eigen::Map<const Eigen::VectorXd>(upper, n_dims));
    gpr_bq_integral_report_t result{};
    result.mean = source.mean;
    result.variance = source.variance;
    result.std_dev = source.std_dev;
    result.prior_integral_variance = source.prior_integral_variance;
    result.explained_variance = source.explained_variance;
    result.mean_shift_variance = source.mean_shift_variance;
    result.aleatoric_variance = source.aleatoric_variance;
    result.epistemic_variance = source.epistemic_variance;
    result.hyperparameter_variance = source.hyperparameter_variance;
    result.loo_calibration_scale = source.loo_calibration_scale;
    result.tp_variance_scale = source.tp_variance_scale;
    result.condition_number = source.condition_number;
    result.effective_nugget = source.effective_nugget;
    result.quadrature_models = source.quadrature_models;
    *report = result;
    return GPR_SUCCESS;
}

int gpr_bq_integrate_report_checked(gpr_bq_t bq, const double* lower,
                                    size_t lower_len, const double* upper,
                                    size_t upper_len, int n_dims,
                                    gpr_bq_integral_report_t* report)
{
    GPR_TRY
    return bq_integrate_report(__func__, bq, lower, lower_len, upper, upper_len,
                               n_dims, report);
    GPR_CATCH
}

static int bq_measure_report(const char* function, gpr_bq_t bq, int kind,
                             const double* lower, size_t lower_len,
                             const double* upper, size_t upper_len,
                             const double* mean, size_t mean_len,
                             const double* covariance, size_t covariance_len,
                             int n_dims,
                             gpr::bo::BayesianQuadratureIntegralReport* out)
{
    if (const int live = guard_bq(function, bq)) return live;
    if (!bq->model->trained()) return fail_in(function, GPR_ERR_NOT_TRAINED);
    if (!out || n_dims != bq->model->dimension() ||
        (kind != GPR_BQ_MEASURE_LEBESGUE_BOX &&
         kind != GPR_BQ_MEASURE_UNIFORM_BOX &&
         kind != GPR_BQ_MEASURE_GAUSSIAN)) {
        return fail_in(function, GPR_ERR_INVALID_ARG);
    }
    gpr::bo::BayesianQuadratureMeasure measure;
    if (kind == GPR_BQ_MEASURE_GAUSSIAN) {
        const long long square = extent_product(n_dims, n_dims);
        GPR_CHECK_EXTENT_IN(function, "mean", mean, mean_len, n_dims);
        GPR_CHECK_EXTENT_IN(function, "covariance", covariance, covariance_len,
                            square);
        if (!mean || !covariance || !all_finite(mean, n_dims) ||
            !all_finite(covariance, square)) {
            return fail_in(function, GPR_ERR_INVALID_ARG);
        }
        measure.kind = gpr::bo::BayesianQuadratureMeasureKind::Gaussian;
        measure.mean = Eigen::Map<const Eigen::VectorXd>(mean, n_dims);
        measure.covariance = bq_matrix(covariance, n_dims, n_dims);
    } else {
        GPR_CHECK_EXTENT_IN(function, "lower", lower, lower_len, n_dims);
        GPR_CHECK_EXTENT_IN(function, "upper", upper, upper_len, n_dims);
        if (!lower || !upper || !all_finite(lower, n_dims) ||
            !all_finite(upper, n_dims)) {
            return fail_in(function, GPR_ERR_INVALID_ARG);
        }
        measure.kind =
            kind == GPR_BQ_MEASURE_UNIFORM_BOX
                ? gpr::bo::BayesianQuadratureMeasureKind::UniformBox
                : gpr::bo::BayesianQuadratureMeasureKind::LebesgueBox;
        measure.lower = Eigen::Map<const Eigen::VectorXd>(lower, n_dims);
        measure.upper = Eigen::Map<const Eigen::VectorXd>(upper, n_dims);
    }
    try {
        *out = bq->model->integrateReport(measure);
    } catch (const std::domain_error& error) {
        return fail(GPR_ERR_UNSUPPORTED, error.what());
    }
    return GPR_SUCCESS;
}

static void bq_fill_uncertainty(
    const gpr::bo::BayesianQuadratureIntegralReport& source,
    gpr_bq_uncertainty_t* report)
{
    report->mean = source.mean;
    report->variance = source.variance;
    report->gp_variance = source.gp_variance;
    report->observation_noise_variance = source.observation_noise_variance;
    report->hyperparameter_variance = source.hyperparameter_variance;
    report->numerical_abs_tolerance = source.numerical_abs_tolerance;
    report->loo_predictive_scale = source.loo_predictive_scale;
    report->variance_model = source.variance_model;
    report->measure_mass = source.measure_mass;
    report->quadrature_models = source.quadrature_models;
}

int gpr_bq_integrate_measure_checked(gpr_bq_t bq, int kind, const double* lower,
                                     size_t lower_len, const double* upper,
                                     size_t upper_len, const double* mean,
                                     size_t mean_len, const double* covariance,
                                     size_t covariance_len, int n_dims,
                                     double* mean_out, double* var_out,
                                     double* mass_out)
{
    GPR_TRY
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!bq->model->trained()) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!mean_out || !var_out || !mass_out)
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    gpr::bo::BayesianQuadratureIntegralReport report;
    const int status = bq_measure_report(
        __func__, bq, kind, lower, lower_len, upper, upper_len, mean, mean_len,
        covariance, covariance_len, n_dims, &report);
    if (status != GPR_SUCCESS) return status;
    *mean_out = report.mean;
    *var_out = report.variance;
    *mass_out = report.measure_mass;
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_integrate_uncertainty_checked(gpr_bq_t bq, int kind,
                                         const double* lower, size_t lower_len,
                                         const double* upper, size_t upper_len,
                                         const double* mean, size_t mean_len,
                                         const double* covariance,
                                         size_t covariance_len, int n_dims,
                                         gpr_bq_uncertainty_t* report)
{
    GPR_TRY
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!bq->model->trained()) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!report) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    gpr::bo::BayesianQuadratureIntegralReport source;
    const int status = bq_measure_report(
        __func__, bq, kind, lower, lower_len, upper, upper_len, mean, mean_len,
        covariance, covariance_len, n_dims, &source);
    if (status != GPR_SUCCESS) return status;
    bq_fill_uncertainty(source, report);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_set_basis(gpr_bq_t bq, int basis)
{
    GPR_TRY
    if (const int live = guard_bq(__func__, bq)) return live;
    gpr::bo::BayesianQuadratureBasis value;
    if (basis == GPR_BQ_BASIS_FOLLOW_CONFIG) {
        value = gpr::bo::BayesianQuadratureBasis::FollowConfig;
    } else if (basis == GPR_BQ_BASIS_NONE) {
        value = gpr::bo::BayesianQuadratureBasis::None;
    } else if (basis == GPR_BQ_BASIS_CONSTANT) {
        value = gpr::bo::BayesianQuadratureBasis::Constant;
    } else if (basis == GPR_BQ_BASIS_AFFINE) {
        value = gpr::bo::BayesianQuadratureBasis::Affine;
    } else {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    bq->model->setBasis(value);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_get_basis(gpr_bq_t bq, int* basis_out)
{
    GPR_TRY
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!basis_out) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    *basis_out = static_cast<int>(bq->model->basis());
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_integrate_checked(gpr_bq_t bq, const double* lower, size_t lower_len,
                             const double* upper, size_t upper_len, int n_dims,
                             double* mean_out, double* var_out)
{
    GPR_TRY
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!bq->model->trained()) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!mean_out || !var_out) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    gpr_bq_integral_report_t report{};
    const int status = bq_integrate_report(__func__, bq, lower, lower_len,
                                           upper, upper_len, n_dims, &report);
    if (status != GPR_SUCCESS) return status;
    *mean_out = report.mean;
    *var_out = report.variance;
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_integrate_cumulative_checked(gpr_bq_t bq, const double* lower,
                                        size_t lower_len,
                                        const double* upper_limits,
                                        size_t upper_limits_len, int n_limits,
                                        int n_dims, double* mean_out,
                                        size_t mean_len, double* covariance_out,
                                        size_t covariance_len)
{
    GPR_TRY
    const long long grid = extent_product(n_limits, n_dims);
    const long long square = extent_product(n_limits, n_limits);
    GPR_CHECK_EXTENT("lower", lower, lower_len, n_dims > 0 ? n_dims : -1);
    GPR_CHECK_EXTENT("upper_limits", upper_limits, upper_limits_len, grid);
    GPR_CHECK_EXTENT("mean_out", mean_out, mean_len,
                     n_limits > 0 ? n_limits : -1);
    GPR_CHECK_EXTENT("covariance_out", covariance_out, covariance_len, square);
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!bq->model->trained()) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!lower || !upper_limits || !mean_out || !covariance_out ||
        n_limits <= 0 || n_dims != bq->model->dimension() ||
        !all_finite(lower, n_dims) || !all_finite(upper_limits, grid)) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    const auto result = bq->model->integrateCumulative(
        Eigen::Map<const Eigen::VectorXd>(lower, n_dims),
        bq_matrix(upper_limits, n_limits, n_dims));
    std::copy(result.mean.data(), result.mean.data() + n_limits, mean_out);
    bq_row_major_view(covariance_out, n_limits, n_limits) = result.covariance;
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_sample_cumulative_checked(gpr_bq_t bq, const double* lower,
                                     size_t lower_len,
                                     const double* upper_limits,
                                     size_t upper_limits_len, int n_limits,
                                     int n_dims, int n_draws, uint64_t seed,
                                     double* draws_out, size_t draws_len)
{
    GPR_TRY
    const long long grid = extent_product(n_limits, n_dims);
    const long long output = extent_product(n_draws, n_limits);
    GPR_CHECK_EXTENT("lower", lower, lower_len, n_dims > 0 ? n_dims : -1);
    GPR_CHECK_EXTENT("upper_limits", upper_limits, upper_limits_len, grid);
    GPR_CHECK_EXTENT("draws_out", draws_out, draws_len, output);
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!bq->model->trained()) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!lower || !upper_limits || !draws_out || n_limits <= 0 ||
        n_draws <= 0 || n_dims != bq->model->dimension() ||
        !all_finite(lower, n_dims) || !all_finite(upper_limits, grid)) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    const Eigen::MatrixXd samples = bq->model->sampleCumulative(
        Eigen::Map<const Eigen::VectorXd>(lower, n_dims),
        bq_matrix(upper_limits, n_limits, n_dims), n_draws, seed);
    bq_row_major_view(draws_out, n_draws, n_limits) = samples;
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_candidate_variance_reduction_checked(
    gpr_bq_t bq, const double* lower, size_t lower_len, const double* upper,
    size_t upper_len, const double* X_candidates, size_t X_cand_len,
    const double* cand_noise_var, size_t cand_noise_len, int n_candidates,
    int n_dims, double* delta_var_out, size_t delta_var_len)
{
    GPR_TRY
    const long long grid = extent_product(n_candidates, n_dims);
    GPR_CHECK_EXTENT("lower", lower, lower_len, n_dims > 0 ? n_dims : -1);
    GPR_CHECK_EXTENT("upper", upper, upper_len, n_dims > 0 ? n_dims : -1);
    GPR_CHECK_EXTENT("X_candidates", X_candidates, X_cand_len, grid);
    GPR_CHECK_EXTENT("delta_var_out", delta_var_out, delta_var_len,
                     n_candidates > 0 ? n_candidates : -1);
    if (cand_noise_var != nullptr) {
        GPR_CHECK_EXTENT("cand_noise_var", cand_noise_var, cand_noise_len,
                         n_candidates > 0 ? n_candidates : -1);
    } else if (cand_noise_len != 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!bq->model->trained()) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!lower || !upper || !X_candidates || !delta_var_out ||
        n_candidates <= 0 || n_dims != bq->model->dimension()) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    Eigen::VectorXd noise;
    const Eigen::VectorXd* noise_pointer = nullptr;
    if (cand_noise_var != nullptr) {
        noise = Eigen::Map<const Eigen::VectorXd>(cand_noise_var, n_candidates);
        noise_pointer = &noise;
    }
    const Eigen::VectorXd result = bq->model->candidateVarianceReduction(
        Eigen::Map<const Eigen::VectorXd>(lower, n_dims),
        Eigen::Map<const Eigen::VectorXd>(upper, n_dims),
        bq_matrix(X_candidates, n_candidates, n_dims), noise_pointer);
    std::copy(result.data(), result.data() + n_candidates, delta_var_out);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_select_batch_candidates_checked(
    gpr_bq_t bq, const double* lower, size_t lower_len, const double* upper,
    size_t upper_len, const double* X_candidates, size_t X_cand_len,
    const double* cand_noise_var, size_t cand_noise_len, int n_candidates,
    int n_dims, int batch_size, int* selected_indices_out,
    size_t selected_indices_len, double* step_reductions_out,
    size_t step_reductions_len)
{
    GPR_TRY
    const long long grid = extent_product(n_candidates, n_dims);
    GPR_CHECK_EXTENT("lower", lower, lower_len, n_dims > 0 ? n_dims : -1);
    GPR_CHECK_EXTENT("upper", upper, upper_len, n_dims > 0 ? n_dims : -1);
    GPR_CHECK_EXTENT("X_candidates", X_candidates, X_cand_len, grid);
    GPR_CHECK_EXTENT("selected_indices_out", selected_indices_out,
                     selected_indices_len, batch_size > 0 ? batch_size : -1);
    GPR_CHECK_EXTENT("step_reductions_out", step_reductions_out,
                     step_reductions_len, batch_size > 0 ? batch_size : -1);
    if (cand_noise_var != nullptr) {
        GPR_CHECK_EXTENT("cand_noise_var", cand_noise_var, cand_noise_len,
                         n_candidates > 0 ? n_candidates : -1);
    } else if (cand_noise_len != 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!bq->model->trained()) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!lower || !upper || !X_candidates || !selected_indices_out ||
        !step_reductions_out || n_candidates <= 0 ||
        n_dims != bq->model->dimension()) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    Eigen::VectorXd noise;
    const Eigen::VectorXd* noise_pointer = nullptr;
    if (cand_noise_var != nullptr) {
        noise = Eigen::Map<const Eigen::VectorXd>(cand_noise_var, n_candidates);
        noise_pointer = &noise;
    }
    const auto result = bq->model->selectBatchCandidates(
        Eigen::Map<const Eigen::VectorXd>(lower, n_dims),
        Eigen::Map<const Eigen::VectorXd>(upper, n_dims),
        bq_matrix(X_candidates, n_candidates, n_dims), noise_pointer,
        batch_size);
    std::copy(result.indices.begin(), result.indices.end(),
              selected_indices_out);
    std::copy(result.reductions.data(), result.reductions.data() + batch_size,
              step_reductions_out);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_calibrate_loo_checked(gpr_bq_t bq, double nominal_probability,
                                 gpr_calibration_report_t* report)
{
    GPR_TRY
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!bq->model->trained()) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!report) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    const auto source = bq->model->calibrateLoo(nominal_probability);
    gpr_calibration_report_t result{};
    bq_copy_calibration(source, result);
    *report = result;
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_bq_calibrate_loo_scores_checked(gpr_bq_t bq, double nominal_probability,
                                        gpr_bq_loo_report_t* report,
                                        double* z_scores_out,
                                        size_t z_scores_len)
{
    GPR_TRY
    if (const int live = guard_bq(__func__, bq)) return live;
    if (!bq->model->trained()) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    const int count = bq->model->observationCount();
    GPR_CHECK_EXTENT("z_scores_out", z_scores_out, z_scores_len, count);
    if (!report || !z_scores_out) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    const auto source = bq->model->calibrateLoo(nominal_probability);
    gpr_bq_loo_report_t result{};
    bq_copy_calibration(source, result.summary);
    result.z_score_count = source.z_scores.size();
    *report = result;
    std::copy(source.z_scores.begin(), source.z_scores.end(), z_scores_out);
    return GPR_SUCCESS;
    GPR_CATCH
}

// ======================================================================
// Section 6c: Posterior-Mean Derivatives
// ======================================================================

namespace {

using RowMatrix =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
namespace posterior = gpr::posterior;

int read_derivative_options(const char* function,
                            const gpr_derivative_options_t* options,
                            posterior::DerivativeOptions& out)
{
    gpr_derivative_options_t local = gpr_derivative_options_defaults();
    if (options) {
        if (options->struct_size < sizeof(std::size_t))
            return fail(
                GPR_ERR_INVALID_ARG,
                (std::string(function) + ": options.struct_size must be "
                                         "sizeof(gpr_derivative_options_t)")
                    .c_str());
        std::memcpy(&local, options,
                    std::min(options->struct_size, sizeof(local)));
    }
    if (local.energy_unit < GPR_ENERGY_UNIT_NATIVE ||
        local.energy_unit > GPR_ENERGY_UNIT_KJ_PER_MOL ||
        local.length_unit < GPR_LENGTH_UNIT_NATIVE ||
        local.length_unit > GPR_LENGTH_UNIT_NANOMETER)
        return fail(GPR_ERR_INVALID_ARG,
                    (std::string(function) + ": unknown unit tag").c_str());
    if (!std::isfinite(local.max_energy_std) ||
        !std::isfinite(local.variance_step) ||
        (local.project_rigid != 0 && local.project_rigid != 1))
        return fail_in(function, GPR_ERR_INVALID_ARG);
    out = posterior::DerivativeOptions{};
    out.energy_unit = static_cast<posterior::EnergyUnit>(local.energy_unit);
    out.length_unit = static_cast<posterior::LengthUnit>(local.length_unit);
    out.project_rigid = local.project_rigid == 1;
    out.max_energy_std = local.max_energy_std;
    out.variance_step = local.variance_step;
    return GPR_SUCCESS;
}

int check_derivative_report(const char* function,
                            const gpr_derivative_report_t* report)
{
    if (report && report->struct_size < sizeof(std::size_t))
        return fail(GPR_ERR_INVALID_ARG,
                    (std::string(function) + ": report.struct_size must be "
                                             "sizeof(gpr_derivative_report_t)")
                        .c_str());
    return GPR_SUCCESS;
}

void write_derivative_report(const posterior::DerivativeReport& core,
                             gpr_derivative_report_t* report)
{
    if (!report) return;
    gpr_derivative_report_t local{};
    local.struct_size = report->struct_size;
    local.energy_unit = static_cast<int>(core.energy_unit);
    local.length_unit = static_cast<int>(core.length_unit);
    local.n_points = core.n_points;
    local.projected = core.projected ? 1 : 0;
    local.max_energy_std = core.max_energy_std;
    local.max_energy_std_point = core.max_energy_std_point;
    local.max_translation_residual = core.max_translation_residual;
    local.max_rotation_residual = core.max_rotation_residual;
    local.factor_appended = core.factor_appended;
    std::memcpy(report, &local, std::min(report->struct_size, sizeof(local)));
}

// Maps a core status; the report is written for success and support refusal.
int finish_derivative(const char* function,
                      const posterior::DerivativeReport& core,
                      gpr_derivative_report_t* report)
{
    switch (core.status) {
        case posterior::DerivativeStatus::Ok:
            write_derivative_report(core, report);
            return GPR_SUCCESS;
        case posterior::DerivativeStatus::OutOfSupport:
            write_derivative_report(core, report);
            return fail(GPR_ERR_OUT_OF_SUPPORT,
                        (std::string(function) + ": " + core.message).c_str());
        case posterior::DerivativeStatus::NotTrained:
            return fail(GPR_ERR_NOT_TRAINED,
                        (std::string(function) + ": " + core.message).c_str());
        case posterior::DerivativeStatus::Unsupported:
            return fail(GPR_ERR_UNSUPPORTED,
                        (std::string(function) + ": " + core.message).c_str());
        case posterior::DerivativeStatus::InvalidArgument:
        default:
            return fail(GPR_ERR_INVALID_ARG,
                        (std::string(function) + ": " + core.message).c_str());
    }
}

int derivative_entry(const char* function, gpr_model_t model,
                     const gpr_derivative_options_t* options,
                     const gpr_derivative_report_t* report, const double* R,
                     int n_points, int n_coords,
                     posterior::DerivativeOptions& parsed)
{
    if (const int live = guard_model(function, model)) return live;
    if (!model->trained || model->model == nullptr)
        return fail_in(function, GPR_ERR_NOT_TRAINED);
    if (!R || n_points <= 0 || n_coords <= 0)
        return fail_in(function, GPR_ERR_INVALID_ARG);
    if (n_coords != model->n_coords)
        return fail(GPR_ERR_INVALID_ARG, (std::string(function) +
                                          ": n_coords mismatch with training")
                                             .c_str());
    if (const int bad = check_derivative_report(function, report)) return bad;
    return read_derivative_options(function, options, parsed);
}

Eigen::MatrixXd point_rows(const double* R, int rows, int cols)
{
    return Eigen::Map<const RowMatrix>(R, rows, cols);
}

// Blocks of `count` row vectors per point.
std::vector<Eigen::MatrixXd> vector_blocks(const double* V, int n_points,
                                           int count, int n_coords)
{
    std::vector<Eigen::MatrixXd> blocks(static_cast<std::size_t>(n_points));
    const std::size_t stride = static_cast<std::size_t>(count) * n_coords;
    for (int b = 0; b < n_points; ++b)
        blocks[static_cast<std::size_t>(b)] =
            Eigen::Map<const RowMatrix>(V + b * stride, count, n_coords);
    return blocks;
}

void store_blocks(const std::vector<Eigen::MatrixXd>& blocks, double* out)
{
    std::size_t offset = 0;
    for (const auto& block: blocks) {
        Eigen::Map<RowMatrix>(out + offset, block.rows(), block.cols()) = block;
        offset += static_cast<std::size_t>(block.size());
    }
}

}  // namespace

gpr_derivative_options_t gpr_derivative_options_defaults(void)
{
    gpr_derivative_options_t options{};
    options.struct_size = sizeof(options);
    options.energy_unit = GPR_ENERGY_UNIT_NATIVE;
    options.length_unit = GPR_LENGTH_UNIT_NATIVE;
    options.project_rigid = 0;
    options.max_energy_std = 0.0;
    options.variance_step = 0.0;
    return options;
}

int gpr_model_mean_hessian_batch(gpr_model_t model,
                                 const gpr_derivative_options_t* options,
                                 const double* R, int n_points, int n_coords,
                                 double* H_out, double* residuals_out,
                                 gpr_derivative_report_t* report)
{
    GPR_TRY
    posterior::DerivativeOptions parsed;
    if (const int bad = derivative_entry(__func__, model, options, report, R,
                                         n_points, n_coords, parsed))
        return bad;
    if (!H_out) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    std::lock_guard<std::mutex> lock(model->derivative_mutex);
    std::vector<Eigen::MatrixXd> hessians;
    Eigen::MatrixXd residuals;
    const auto core = posterior::meanHessians(
        *model->model, point_rows(R, n_points, n_coords), parsed, hessians,
        residuals_out ? &residuals : nullptr);
    if (core.ok()) {
        store_blocks(hessians, H_out);
        if (residuals_out)
            Eigen::Map<RowMatrix>(residuals_out, n_points, 6) = residuals;
    }
    return finish_derivative(__func__, core, report);
    GPR_CATCH
}

int gpr_model_mean_hessian_batch_checked(
    gpr_model_t model, const gpr_derivative_options_t* options, const double* R,
    size_t R_len, int n_points, int n_coords, double* H_out, size_t H_len,
    double* residuals_out, size_t residuals_len,
    gpr_derivative_report_t* report)
{
    long long grid = 0, h_need = 0, residuals = 0;
    GPR_CHECKED_COUNT(grid, n_points, n_coords);
    GPR_CHECKED_COUNT(h_need, n_points, n_coords, n_coords);
    GPR_CHECKED_COUNT(residuals, n_points, 6);
    GPR_CHECK_EXTENT("R", R, R_len, grid);
    GPR_CHECK_EXTENT("H_out", H_out, H_len, h_need);
    GPR_CHECK_EXTENT("residuals_out", residuals_out, residuals_len, residuals);
    return gpr_model_mean_hessian_batch(model, options, R, n_points, n_coords,
                                        H_out, residuals_out, report);
}

int gpr_model_mean_hessian_action_batch(gpr_model_t model,
                                        const gpr_derivative_options_t* options,
                                        const double* R, int n_points,
                                        int n_coords, const double* V,
                                        int n_vectors, double* Hv_out,
                                        gpr_derivative_report_t* report)
{
    GPR_TRY
    posterior::DerivativeOptions parsed;
    if (const int bad = derivative_entry(__func__, model, options, report, R,
                                         n_points, n_coords, parsed))
        return bad;
    if (!V || !Hv_out || n_vectors <= 0) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    std::lock_guard<std::mutex> lock(model->derivative_mutex);
    std::vector<Eigen::MatrixXd> actions;
    const auto core = posterior::meanHessianActions(
        *model->model, point_rows(R, n_points, n_coords),
        vector_blocks(V, n_points, n_vectors, n_coords), parsed, actions);
    if (core.ok()) store_blocks(actions, Hv_out);
    return finish_derivative(__func__, core, report);
    GPR_CATCH
}

int gpr_model_mean_hessian_action_batch_checked(
    gpr_model_t model, const gpr_derivative_options_t* options, const double* R,
    size_t R_len, int n_points, int n_coords, const double* V, size_t V_len,
    int n_vectors, double* Hv_out, size_t Hv_len,
    gpr_derivative_report_t* report)
{
    long long grid = 0, vectors = 0;
    GPR_CHECKED_COUNT(grid, n_points, n_coords);
    GPR_CHECKED_COUNT(vectors, n_points, n_coords, n_vectors);
    GPR_CHECK_EXTENT("R", R, R_len, grid);
    GPR_CHECK_EXTENT("V", V, V_len, vectors);
    GPR_CHECK_EXTENT("Hv_out", Hv_out, Hv_len, vectors);
    return gpr_model_mean_hessian_action_batch(
        model, options, R, n_points, n_coords, V, n_vectors, Hv_out, report);
}

int gpr_model_hessian_bilinear_covariance(
    gpr_model_t model, const gpr_derivative_options_t* options, const double* R,
    int n_points, int n_coords, const double* V, int n_left, const double* W,
    int n_right, double* cov_out, gpr_derivative_report_t* report)
{
    GPR_TRY
    posterior::DerivativeOptions parsed;
    if (const int bad = derivative_entry(__func__, model, options, report, R,
                                         n_points, n_coords, parsed))
        return bad;
    if (!V || !W || !cov_out || n_left <= 0 || n_right <= 0)
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    std::lock_guard<std::mutex> lock(model->derivative_mutex);
    std::vector<Eigen::MatrixXd> covariance;
    const auto core = posterior::hessianBilinearCovariance(
        *model->model, point_rows(R, n_points, n_coords),
        vector_blocks(V, n_points, n_left, n_coords),
        vector_blocks(W, n_points, n_right, n_coords), parsed, covariance);
    if (core.ok()) store_blocks(covariance, cov_out);
    return finish_derivative(__func__, core, report);
    GPR_CATCH
}

int gpr_model_hessian_bilinear_covariance_checked(
    gpr_model_t model, const gpr_derivative_options_t* options, const double* R,
    size_t R_len, int n_points, int n_coords, const double* V, size_t V_len,
    int n_left, const double* W, size_t W_len, int n_right, double* cov_out,
    size_t cov_len, gpr_derivative_report_t* report)
{
    long long grid = 0, v_need = 0, w_need = 0, cov_need = 0;
    GPR_CHECKED_COUNT(grid, n_points, n_coords);
    GPR_CHECKED_COUNT(v_need, n_points, n_coords, n_left);
    GPR_CHECKED_COUNT(w_need, n_points, n_coords, n_right);
    GPR_CHECKED_COUNT(cov_need, n_left, n_right, n_left, n_right, n_points);
    GPR_CHECK_EXTENT("R", R, R_len, grid);
    GPR_CHECK_EXTENT("V", V, V_len, v_need);
    GPR_CHECK_EXTENT("W", W, W_len, w_need);
    GPR_CHECK_EXTENT("cov_out", cov_out, cov_len, cov_need);
    return gpr_model_hessian_bilinear_covariance(model, options, R, n_points,
                                                 n_coords, V, n_left, W,
                                                 n_right, cov_out, report);
}

int gpr_model_hessian_trace_variance(gpr_model_t model,
                                     const gpr_derivative_options_t* options,
                                     const double* R, int n_points,
                                     int n_coords, const double* A,
                                     double* var_out,
                                     gpr_derivative_report_t* report)
{
    GPR_TRY
    posterior::DerivativeOptions parsed;
    if (const int bad = derivative_entry(__func__, model, options, report, R,
                                         n_points, n_coords, parsed))
        return bad;
    if (!A || !var_out) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    std::lock_guard<std::mutex> lock(model->derivative_mutex);
    Eigen::VectorXd variances;
    const auto core = posterior::hessianTraceVariance(
        *model->model, point_rows(R, n_points, n_coords),
        vector_blocks(A, n_points, n_coords, n_coords), parsed, variances);
    if (core.ok()) Eigen::Map<Eigen::VectorXd>(var_out, n_points) = variances;
    return finish_derivative(__func__, core, report);
    GPR_CATCH
}

int gpr_model_hessian_trace_variance_checked(
    gpr_model_t model, const gpr_derivative_options_t* options, const double* R,
    size_t R_len, int n_points, int n_coords, const double* A, size_t A_len,
    double* var_out, size_t var_len, gpr_derivative_report_t* report)
{
    long long grid = 0, a_need = 0, var_need = 0;
    GPR_CHECKED_COUNT(grid, n_points, n_coords);
    GPR_CHECKED_COUNT(a_need, n_points, n_coords, n_coords);
    GPR_CHECKED_COUNT(var_need, n_points);
    GPR_CHECK_EXTENT("R", R, R_len, grid);
    GPR_CHECK_EXTENT("A", A, A_len, a_need);
    GPR_CHECK_EXTENT("var_out", var_out, var_len, var_need);
    return gpr_model_hessian_trace_variance(model, options, R, n_points,
                                            n_coords, A, var_out, report);
}

int gpr_model_posterior_variance_batch(gpr_model_t model,
                                       const gpr_derivative_options_t* options,
                                       const double* R, int n_points,
                                       int n_coords, double* var_E_out,
                                       double* var_G_out,
                                       gpr_derivative_report_t* report)
{
    GPR_TRY
    posterior::DerivativeOptions parsed;
    if (const int bad = derivative_entry(__func__, model, options, report, R,
                                         n_points, n_coords, parsed))
        return bad;
    if (!var_E_out || !var_G_out) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    std::lock_guard<std::mutex> lock(model->derivative_mutex);
    Eigen::VectorXd energy;
    Eigen::MatrixXd gradient;
    const auto core = posterior::posteriorVariances(
        *model->model, point_rows(R, n_points, n_coords), parsed, energy,
        gradient);
    if (core.ok()) {
        Eigen::Map<Eigen::VectorXd>(var_E_out, n_points) = energy;
        Eigen::Map<RowMatrix>(var_G_out, n_points, n_coords) = gradient;
    }
    return finish_derivative(__func__, core, report);
    GPR_CATCH
}

int gpr_model_posterior_variance_batch_checked(
    gpr_model_t model, const gpr_derivative_options_t* options, const double* R,
    size_t R_len, int n_points, int n_coords, double* var_E_out,
    size_t var_E_len, double* var_G_out, size_t var_G_len,
    gpr_derivative_report_t* report)
{
    const long long grid = extent_product(n_points, n_coords);
    GPR_CHECK_EXTENT("R", R, R_len, grid);
    GPR_CHECK_EXTENT("var_E_out", var_E_out, var_E_len,
                     n_points > 0 ? n_points : -1);
    GPR_CHECK_EXTENT("var_G_out", var_G_out, var_G_len, grid);
    return gpr_model_posterior_variance_batch(
        model, options, R, n_points, n_coords, var_E_out, var_G_out, report);
}

int gpr_model_posterior_covariance_batch(
    gpr_model_t model, const gpr_derivative_options_t* options, const double* R,
    int n_points, int n_coords, double* cov_out,
    gpr_derivative_report_t* report)
{
    GPR_TRY
    posterior::DerivativeOptions parsed;
    if (const int bad = derivative_entry(__func__, model, options, report, R,
                                         n_points, n_coords, parsed))
        return bad;
    if (!cov_out) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    std::lock_guard<std::mutex> lock(model->derivative_mutex);
    Eigen::MatrixXd covariance;
    const auto core = posterior::posteriorJointCovariance(
        *model->model, point_rows(R, n_points, n_coords), parsed, covariance);
    if (core.ok())
        Eigen::Map<RowMatrix>(cov_out, covariance.rows(), covariance.cols()) =
            covariance;
    return finish_derivative(__func__, core, report);
    GPR_CATCH
}

int gpr_model_posterior_covariance_batch_checked(
    gpr_model_t model, const gpr_derivative_options_t* options, const double* R,
    size_t R_len, int n_points, int n_coords, double* cov_out, size_t cov_len,
    gpr_derivative_report_t* report)
{
    // An empty n_coords is an empty call, not one channel per point.
    const long long channels = n_coords > 0 ? n_coords + 1LL : -1;
    long long grid = 0, cov_need = 0;
    GPR_CHECKED_COUNT(grid, n_points, n_coords);
    GPR_CHECKED_COUNT(cov_need, n_points, channels, n_points, channels);
    GPR_CHECK_EXTENT("R", R, R_len, grid);
    GPR_CHECK_EXTENT("cov_out", cov_out, cov_len, cov_need);
    return gpr_model_posterior_covariance_batch(model, options, R, n_points,
                                                n_coords, cov_out, report);
}

int gpr_model_condition_fixed(gpr_model_t model,
                              const gpr_derivative_options_t* options,
                              const double* R_new, const double* E_new,
                              const double* G_new, int n_new,
                              const double* R_query, int n_query, int n_coords,
                              double* E_out, double* G_out, double* var_E_out,
                              double* var_G_out,
                              gpr_derivative_report_t* report)
{
    GPR_TRY
    posterior::DerivativeOptions parsed;
    if (const int bad = derivative_entry(__func__, model, options, report,
                                         R_query, n_query, n_coords, parsed))
        return bad;
    if (!R_new || !E_new || !G_new || n_new <= 0 || !E_out || !G_out ||
        !var_E_out || !var_G_out)
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    std::lock_guard<std::mutex> lock(model->derivative_mutex);
    gpr::Observation added;
    added.R = Eigen::Map<const gpr::FieldMatrixd>(R_new, n_new, n_coords);
    added.E.resize(n_new, 1);
    for (int i = 0; i < n_new; ++i)
        added.E(i, 0) = E_new[i];
    added.G = Eigen::Map<const gpr::FieldMatrixd>(G_new, n_new, n_coords);
    Eigen::VectorXd energy, energy_variance;
    Eigen::MatrixXd gradient, gradient_variance;
    const auto core = posterior::conditionFixed(
        *model->model, model->training_data, added,
        point_rows(R_query, n_query, n_coords), parsed, energy, gradient,
        energy_variance, gradient_variance);
    if (core.ok()) {
        Eigen::Map<Eigen::VectorXd>(E_out, n_query) = energy;
        Eigen::Map<RowMatrix>(G_out, n_query, n_coords) = gradient;
        Eigen::Map<Eigen::VectorXd>(var_E_out, n_query) = energy_variance;
        Eigen::Map<RowMatrix>(var_G_out, n_query, n_coords) = gradient_variance;
    }
    return finish_derivative(__func__, core, report);
    GPR_CATCH
}

int gpr_model_condition_fixed_checked(
    gpr_model_t model, const gpr_derivative_options_t* options,
    const double* R_new, size_t R_new_len, const double* E_new,
    size_t E_new_len, const double* G_new, size_t G_new_len, int n_new,
    const double* R_query, size_t R_query_len, int n_query, int n_coords,
    double* E_out, size_t E_len, double* G_out, size_t G_len, double* var_E_out,
    size_t var_E_len, double* var_G_out, size_t var_G_len,
    gpr_derivative_report_t* report)
{
    const long long added = extent_product(n_new, n_coords);
    const long long grid = extent_product(n_query, n_coords);
    const long long rows = n_query > 0 ? n_query : -1;
    GPR_CHECK_EXTENT("R_new", R_new, R_new_len, added);
    GPR_CHECK_EXTENT("E_new", E_new, E_new_len, n_new > 0 ? n_new : -1);
    GPR_CHECK_EXTENT("G_new", G_new, G_new_len, added);
    GPR_CHECK_EXTENT("R_query", R_query, R_query_len, grid);
    GPR_CHECK_EXTENT("E_out", E_out, E_len, rows);
    GPR_CHECK_EXTENT("G_out", G_out, G_len, grid);
    GPR_CHECK_EXTENT("var_E_out", var_E_out, var_E_len, rows);
    GPR_CHECK_EXTENT("var_G_out", var_G_out, var_G_len, grid);
    return gpr_model_condition_fixed(model, options, R_new, E_new, G_new, n_new,
                                     R_query, n_query, n_coords, E_out, G_out,
                                     var_E_out, var_G_out, report);
}

int gpr_model_condition_fixed_hessian(
    gpr_model_t model, const gpr_derivative_options_t* options,
    const double* R_new, const double* E_new, const double* G_new, int n_new,
    const double* H_new, gpr_hvp_fn hvp, void* user_data, const double* R_query,
    int n_query, int n_coords, double* E_out, double* G_out, double* var_E_out,
    double* var_G_out, gpr_derivative_report_t* report)
{
    GPR_TRY
    posterior::DerivativeOptions parsed;
    if (const int bad = derivative_entry(__func__, model, options, report,
                                         R_query, n_query, n_coords, parsed))
        return bad;
    if (!R_new || !E_new || !G_new || n_new <= 0 || !E_out || !G_out ||
        !var_E_out || !var_G_out)
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (H_new && hvp)
        return fail(GPR_ERR_INVALID_ARG,
                    "gpr_model_condition_fixed_hessian: specify at most one of "
                    "H_new and hvp");
    if ((H_new || hvp) && n_new != 1)
        return fail(GPR_ERR_INVALID_ARG,
                    "gpr_model_condition_fixed_hessian: fixed-point Hessian "
                    "requires n_new == 1");
    std::lock_guard<std::mutex> lock(model->derivative_mutex);
    gpr::Observation added;
    added.R = Eigen::Map<const gpr::FieldMatrixd>(R_new, n_new, n_coords);
    added.E.resize(n_new, 1);
    for (int i = 0; i < n_new; ++i)
        added.E(i, 0) = E_new[i];
    added.G = Eigen::Map<const gpr::FieldMatrixd>(G_new, n_new, n_coords);
    Eigen::MatrixXd fixed_hessian;
    posterior::HessianAction hvp_action;
    if (H_new)
        fixed_hessian = Eigen::Map<const RowMatrix>(H_new, n_coords, n_coords);
    if (hvp) {
        hvp_action = [hvp, user_data, R_new, n_coords](
                         const Eigen::VectorXd& direction,
                         Eigen::VectorXd& hv) -> bool {
            if (direction.size() != n_coords) return false;
            hv.resize(n_coords);
            hv.setConstant(std::numeric_limits<double>::quiet_NaN());
            hvp(n_coords, R_new, direction.data(), hv.data(), user_data);
            return hv.allFinite();
        };
    }
    Eigen::VectorXd energy, energy_variance;
    Eigen::MatrixXd gradient, gradient_variance;
    const auto core = posterior::conditionFixed(
        *model->model, model->training_data, added,
        H_new ? &fixed_hessian : nullptr, hvp ? &hvp_action : nullptr,
        point_rows(R_query, n_query, n_coords), parsed, energy, gradient,
        energy_variance, gradient_variance);
    if (core.ok()) {
        Eigen::Map<Eigen::VectorXd>(E_out, n_query) = energy;
        Eigen::Map<RowMatrix>(G_out, n_query, n_coords) = gradient;
        Eigen::Map<Eigen::VectorXd>(var_E_out, n_query) = energy_variance;
        Eigen::Map<RowMatrix>(var_G_out, n_query, n_coords) = gradient_variance;
    }
    return finish_derivative(__func__, core, report);
    GPR_CATCH
}

int gpr_model_condition_fixed_hessian_checked(
    gpr_model_t model, const gpr_derivative_options_t* options,
    const double* R_new, size_t R_new_len, const double* E_new,
    size_t E_new_len, const double* G_new, size_t G_new_len, int n_new,
    const double* H_new, size_t H_new_len, gpr_hvp_fn hvp, void* user_data,
    const double* R_query, size_t R_query_len, int n_query, int n_coords,
    double* E_out, size_t E_len, double* G_out, size_t G_len, double* var_E_out,
    size_t var_E_len, double* var_G_out, size_t var_G_len,
    gpr_derivative_report_t* report)
{
    const long long added = extent_product(n_new, n_coords);
    const long long grid = extent_product(n_query, n_coords);
    const long long rows = n_query > 0 ? n_query : -1;
    GPR_CHECK_EXTENT("R_new", R_new, R_new_len, added);
    GPR_CHECK_EXTENT("E_new", E_new, E_new_len, n_new > 0 ? n_new : -1);
    GPR_CHECK_EXTENT("G_new", G_new, G_new_len, added);
    GPR_CHECK_EXTENT("H_new", H_new, H_new_len,
                     extent_product(n_coords, n_coords));
    GPR_CHECK_EXTENT("R_query", R_query, R_query_len, grid);
    GPR_CHECK_EXTENT("E_out", E_out, E_len, rows);
    GPR_CHECK_EXTENT("G_out", G_out, G_len, grid);
    GPR_CHECK_EXTENT("var_E_out", var_E_out, var_E_len, rows);
    GPR_CHECK_EXTENT("var_G_out", var_G_out, var_G_len, grid);
    return gpr_model_condition_fixed_hessian(
        model, options, R_new, E_new, G_new, n_new, H_new, hvp, user_data,
        R_query, n_query, n_coords, E_out, G_out, var_E_out, var_G_out, report);
}

// ======================================================================
// Section 6d: Harmonic Rate Prefactors
// ======================================================================

namespace {

namespace htst = gpr::htst;

int read_htst_options(const char* function, const gpr_htst_options_t* options,
                      gpr_htst_options_t& out)
{
    gpr_htst_options_t local = gpr_htst_options_defaults();
    if (options) {
        if (options->struct_size < sizeof(std::size_t))
            return fail(GPR_ERR_INVALID_ARG, (std::string(function) +
                                              ": options.struct_size must be "
                                              "sizeof(gpr_htst_options_t)")
                                                 .c_str());
        std::memcpy(&local, options,
                    std::min(options->struct_size, sizeof(local)));
    }
    const auto flag = [](int value) { return value == 0 || value == 1; };
    if (!flag(local.enabled) || !flag(local.project_translation) ||
        !flag(local.project_rotation) || local.mode < GPR_HTST_REFINED ||
        local.mode > GPR_HTST_SURROGATE || local.max_measured < 0 ||
        !(local.omega_scale > 0.0) || !std::isnormal(local.omega_scale) ||
        !(local.tolerance > 0.0) || !std::isfinite(local.tolerance) ||
        !(local.fd_step > 0.0) || !std::isfinite(local.fd_step) ||
        !std::isfinite(local.variance_step))
        return fail(GPR_ERR_INVALID_ARG,
                    (std::string(function) + ": invalid HTST option").c_str());
    local.struct_size = sizeof(local);
    out = local;
    return GPR_SUCCESS;
}

bool normal_positive(const double* values, int n)
{
    return std::all_of(values, values + n, [](double value) {
        return value > 0.0 && std::isnormal(value);
    });
}

int check_masses(const char* function, const double* masses, int n_masses,
                 int n_coords)
{
    if (!masses && n_masses == 0) return GPR_SUCCESS;
    if (!masses || n_masses <= 0 || 3LL * n_masses != n_coords ||
        !normal_positive(masses, n_masses))
        return fail(GPR_ERR_INVALID_ARG,
                    (std::string(function) +
                     ": masses must be NULL or n_coords / 3 positive normal "
                     "values")
                        .c_str());
    return GPR_SUCCESS;
}

htst::Options core_htst_options(const gpr_htst_options_t& options,
                                const double* masses, int n_masses)
{
    htst::Options out;
    if (masses && n_masses > 0)
        out.masses = Eigen::Map<const Eigen::VectorXd>(masses, n_masses);
    out.project_translation = options.project_translation != 0;
    out.project_rotation = options.project_rotation != 0;
    out.omega_scale = options.omega_scale;
    out.tolerance = options.tolerance;
    out.max_measured = options.max_measured;
    out.fd_step = options.fd_step;
    out.variance_step =
        options.variance_step > 0.0 ? options.variance_step : 0.0;
    return out;
}

StoredHalf stored_half(const htst::Half& h, int n_coords)
{
    StoredHalf out;
    out.present = true;
    gpr_htst_half_t& half = out.half;
    half.struct_size = sizeof(half);
    half.status = static_cast<int>(h.status);
    half.kind = static_cast<int>(h.kind);
    half.source = static_cast<int>(h.source);
    half.n_coords = n_coords;
    half.n_projected = h.n_projected;
    half.n_modes = h.n_modes;
    half.n_negative = h.n_negative;
    half.oracle_calls = h.oracle_calls;
    half.n_measured = h.n_measured;
    half.converged = h.converged ? 1 : 0;
    half.ln_sum = h.ln_sum;
    half.ln_sum_std = h.ln_sum_std;
    half.imaginary_frequency = h.imaginary_frequency;
    half.omega_scale = h.omega_scale;
    out.frequencies.assign(static_cast<std::size_t>(n_coords), 0.0);
    out.measured.assign(static_cast<std::size_t>(n_coords), 0);
    for (Eigen::Index i = 0; i < h.frequencies.size() && i < n_coords; ++i)
        out.frequencies[static_cast<std::size_t>(i)] = h.frequencies(i);
    for (std::size_t i = 0;
         i < h.measured.size() && i < static_cast<std::size_t>(n_coords); ++i)
        out.measured[i] = h.measured[i];
    out.message = h.message;
    return out;
}

int check_half_out(const char* function, const gpr_htst_half_t* half)
{
    if (!half || half->struct_size < sizeof(std::size_t))
        return fail(
            GPR_ERR_INVALID_ARG,
            (std::string(function) + ": half must be set with struct_size = "
                                     "sizeof(gpr_htst_half_t)")
                .c_str());
    return GPR_SUCCESS;
}

void write_half(const StoredHalf& stored, gpr_htst_half_t* half,
                double* frequencies_out, int* measured_out)
{
    gpr_htst_half_t local = stored.half;
    local.struct_size = half->struct_size;
    std::memcpy(half, &local, std::min(half->struct_size, sizeof(local)));
    if (frequencies_out)
        std::copy(stored.frequencies.begin(), stored.frequencies.end(),
                  frequencies_out);
    if (measured_out)
        std::copy(stored.measured.begin(), stored.measured.end(), measured_out);
}

// The C half has no message field: an unavailable half leaves its reason in
// gpr_last_error() while gpr_last_status() stays GPR_SUCCESS.
void write_reported_half(const StoredHalf& stored, gpr_htst_half_t* half,
                         double* frequencies_out, int* measured_out)
{
    write_half(stored, half, frequencies_out, measured_out);
    if (stored.half.status == GPR_HTST_UNAVAILABLE && !stored.message.empty())
        set_error(stored.message.c_str());
}

int reject_negative_coords(const char* function, int n_coords)
{
    if (n_coords >= 0) return GPR_SUCCESS;
    return fail(
        GPR_ERR_INVALID_ARG,
        (std::string(function) + ": n_coords must not be negative").c_str());
}

int read_stored_half(const char* function, const StoredHalves& halves,
                     int point, gpr_htst_half_t* half, double* frequencies_out,
                     int* measured_out, int n_coords)
{
    if (const int bad = check_half_out(function, half)) return bad;
    if (point < GPR_HTST_REACTANT || point > GPR_HTST_PRODUCT)
        return fail_in(function, GPR_ERR_INVALID_ARG);
    if (const int bad = reject_negative_coords(function, n_coords)) return bad;
    const StoredHalf& stored = halves[static_cast<std::size_t>(point)];
    if (!stored.present)
        return fail(GPR_ERR_UNSUPPORTED,
                    (std::string(function) +
                     ": no prefactor half was computed for this point")
                        .c_str());
    if ((frequencies_out || measured_out) && n_coords != stored.half.n_coords)
        return fail(GPR_ERR_INVALID_ARG,
                    (std::string(function) +
                     ": n_coords must be the search's moving coordinates")
                        .c_str());
    write_reported_half(stored, half, frequencies_out, measured_out);
    return GPR_SUCCESS;
}

htst::GradientOracle c_gradient_oracle(gpr_oracle_fn oracle, void* user_data,
                                       int n_coords, const OracleFlag& failed)
{
    return [oracle, user_data, n_coords,
            failed](const Eigen::VectorXd& x) -> Eigen::VectorXd {
        double e = 0.0;
        Eigen::VectorXd g(n_coords);
        oracle(n_coords, x.data(), &e, g.data(), user_data);
        if (!std::isfinite(e) || !g.allFinite())
            throw_oracle_failure(failed, "non-finite energy or gradient");
        return g;
    };
}

StoredHalves stored_halves(const htst::SearchHalves& halves)
{
    StoredHalves out;
    for (std::size_t k = 0; k < halves.size(); ++k)
        if (halves[k]) out[k] = stored_half(*halves[k], halves[k]->n_coords);
    return out;
}

}  // namespace

gpr_htst_options_t gpr_htst_options_defaults(void)
{
    gpr_htst_options_t options{};
    options.struct_size = sizeof(options);
    options.enabled = 1;
    options.mode = GPR_HTST_REFINED;
    options.project_translation = 1;
    options.project_rotation = 1;
    options.max_measured = 0;
    options.omega_scale = 1.0;
    options.tolerance = 1e-3;
    options.fd_step = 1e-3;
    options.variance_step = 0.0;
    return options;
}

int gpr_htst_half_from_hessian(const gpr_htst_options_t* options,
                               const double* masses, int n_masses,
                               const double* H, const double* x, int n_coords,
                               int kind, double* frequencies_out,
                               gpr_htst_half_t* half)
{
    GPR_TRY
    gpr_htst_options_t parsed;
    if (const int bad = read_htst_options(__func__, options, parsed))
        return bad;
    if (const int bad = check_half_out(__func__, half)) return bad;
    if (!H || !x || n_coords <= 0 ||
        (kind != GPR_HTST_MINIMUM && kind != GPR_HTST_SADDLE))
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (const int bad = check_masses(__func__, masses, n_masses, n_coords))
        return bad;
    const Eigen::MatrixXd hessian =
        Eigen::Map<const RowMatrix>(H, n_coords, n_coords);
    const Eigen::VectorXd point =
        Eigen::Map<const Eigen::VectorXd>(x, n_coords);
    const htst::Half core =
        htst::fromHessian(hessian, point, static_cast<htst::Kind>(kind),
                          core_htst_options(parsed, masses, n_masses));
    write_reported_half(stored_half(core, n_coords), half, frequencies_out,
                        nullptr);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_htst_half_from_hessian_checked(
    const gpr_htst_options_t* options, const double* masses, size_t masses_len,
    int n_masses, const double* H, size_t H_len, const double* x, size_t x_len,
    int n_coords, int kind, double* frequencies_out, size_t frequencies_len,
    gpr_htst_half_t* half)
{
    const long long extent = n_coords > 0 ? n_coords : -1;
    GPR_CHECK_EXTENT("masses", masses, masses_len,
                     n_masses > 0 ? n_masses : -1);
    GPR_CHECK_EXTENT("H", H, H_len, extent_product(n_coords, n_coords));
    GPR_CHECK_EXTENT("x", x, x_len, extent);
    GPR_CHECK_EXTENT("frequencies_out", frequencies_out, frequencies_len,
                     extent);
    return gpr_htst_half_from_hessian(options, masses, n_masses, H, x, n_coords,
                                      kind, frequencies_out, half);
}

int gpr_htst_half(gpr_model_t model, gpr_oracle_fn oracle, void* user_data,
                  const gpr_htst_options_t* options, const double* masses,
                  int n_masses, const double* x, int n_coords, int kind,
                  double* frequencies_out, int* measured_out,
                  gpr_htst_half_t* half)
{
    GPR_TRY
    gpr_htst_options_t parsed;
    if (const int bad = read_htst_options(__func__, options, parsed))
        return bad;
    if (const int bad = check_half_out(__func__, half)) return bad;
    if (!x || n_coords <= 0 ||
        (kind != GPR_HTST_MINIMUM && kind != GPR_HTST_SADDLE))
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (!all_finite(x, n_coords))
        return fail(GPR_ERR_INVALID_ARG, "gpr_htst_half: x must be finite");
    if (const int bad = check_masses(__func__, masses, n_masses, n_coords))
        return bad;
    const bool needs_model = parsed.mode != GPR_HTST_MEASURED;
    // A mode that uses the model reports a dead or untrained model before
    // the oracle requirement. MEASURED still needs an oracle; a model, when
    // present, supplies geometry and must match x when masses are supplied.
    if (needs_model) {
        if (const int live = guard_model(__func__, model)) return live;
        if (!model->trained || model->model == nullptr)
            return GPR_FAIL(GPR_ERR_NOT_TRAINED);
        if (n_coords != model->n_coords)
            return fail(GPR_ERR_INVALID_ARG,
                        "gpr_htst_half: n_coords mismatch with training");
    } else if (model != nullptr) {
        if (const int live = guard_model(__func__, model)) return live;
        if (n_masses > 0 && model->n_coords > 0 && n_coords != model->n_coords)
            return fail(GPR_ERR_INVALID_ARG,
                        "gpr_htst_half: n_coords mismatch with training");
    }
    const Eigen::VectorXd point =
        Eigen::Map<const Eigen::VectorXd>(x, n_coords);
    bool has_conditioned_hessian = false;
    if (needs_model && parsed.mode == GPR_HTST_REFINED && !oracle) {
        std::lock_guard<std::mutex> lock(model->derivative_mutex);
        Eigen::MatrixXd fixed_hessian;
        has_conditioned_hessian =
            model->model->findConditionedHessian(point, fixed_hessian);
    }
    const bool needs_oracle =
        parsed.mode != GPR_HTST_SURROGATE && !has_conditioned_hessian;
    if (needs_oracle && !oracle)
        return fail(GPR_ERR_INVALID_ARG,
                    "gpr_htst_half: this mode needs an oracle");
    const htst::Options core_options =
        core_htst_options(parsed, masses, n_masses);
    const auto core_kind = static_cast<htst::Kind>(kind);
    auto failed = make_oracle_flag();
    const htst::GradientOracle gradient =
        oracle ? c_gradient_oracle(oracle, user_data, n_coords, failed)
               : htst::GradientOracle{};
    const htst::Half core = run_search(failed, [&] {
        if (parsed.mode == GPR_HTST_MEASURED) {
            htst::Options measured_options = core_options;
            if (model != nullptr && model->initialized) {
                std::lock_guard<std::mutex> lock(model->derivative_mutex);
                const gpr::AtomsConfiguration& atoms =
                    model->model != nullptr ? model->model->getAtomsConfig()
                                            : model->atoms_config;
                measured_options =
                    htst::geometryOptions(core_options, atoms, point.size());
            }
            return htst::measured(gradient, point, core_kind, measured_options);
        }
        std::unique_lock<std::mutex> lock(model->derivative_mutex);
        if (parsed.mode == GPR_HTST_SURROGATE)
            return htst::surrogate(*model->model, point, core_kind,
                                   core_options);
        // The caller's oracle runs with the lock released, so a callback
        // that reaches this model again cannot deadlock and other threads
        // are not held behind user code. The lock is retaken before the
        // posterior is read again.
        htst::GradientOracle unlocked;
        if (gradient)
            unlocked = [&lock, &gradient](const Eigen::VectorXd& at) {
                struct Relock {
                    std::unique_lock<std::mutex>& held;
                    ~Relock() noexcept
                    {
                        try {
                            held.lock();
                        } catch (...) {
                        }
                    }
                } relock{lock};
                lock.unlock();
                return gradient(at);
            };
        return htst::refined(*model->model, unlocked, point, core_kind,
                             core_options);
    });
    write_reported_half(stored_half(core, n_coords), half, frequencies_out,
                        measured_out);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_htst_half_checked(gpr_model_t model, gpr_oracle_fn oracle,
                          void* user_data, const gpr_htst_options_t* options,
                          const double* masses, size_t masses_len, int n_masses,
                          const double* x, size_t x_len, int n_coords, int kind,
                          double* frequencies_out, size_t frequencies_len,
                          int* measured_out, size_t measured_len,
                          gpr_htst_half_t* half)
{
    const long long extent = n_coords > 0 ? n_coords : -1;
    GPR_CHECK_EXTENT("masses", masses, masses_len,
                     n_masses > 0 ? n_masses : -1);
    GPR_CHECK_EXTENT("x", x, x_len, extent);
    GPR_CHECK_EXTENT("frequencies_out", frequencies_out, frequencies_len,
                     extent);
    GPR_CHECK_EXTENT("measured_out", measured_out, measured_len, extent);
    return gpr_htst_half(model, oracle, user_data, options, masses, n_masses, x,
                         n_coords, kind, frequencies_out, measured_out, half);
}

int gpr_htst_ln_prefactor(const gpr_htst_half_t* minimum,
                          const gpr_htst_half_t* saddle, double* ln_nu,
                          double* ln_nu_std)
{
    GPR_TRY
    const auto usable = [](const gpr_htst_half_t* half, int kind) {
        return half &&
               half->struct_size >=
                   offsetof(gpr_htst_half_t, omega_scale) + sizeof(double) &&
               half->omega_scale > 0.0 && std::isnormal(half->omega_scale) &&
               half->kind == kind &&
               (half->status == GPR_HTST_OK ||
                half->status == GPR_HTST_NOT_CONVERGED) &&
               half->n_coords > 0 && half->n_modes >= 0 &&
               std::isfinite(half->ln_sum) && std::isfinite(half->ln_sum_std) &&
               half->ln_sum_std >= 0.0;
    };
    if (!ln_nu || !usable(minimum, GPR_HTST_MINIMUM) ||
        !usable(saddle, GPR_HTST_SADDLE))
        return fail(GPR_ERR_INVALID_ARG,
                    "gpr_htst_ln_prefactor needs a usable minimum half and a "
                    "usable saddle half");
    if (minimum->n_coords != saddle->n_coords)
        return fail(GPR_ERR_INVALID_ARG,
                    "gpr_htst_ln_prefactor needs both halves of the same "
                    "system (equal n_coords)");
    if (minimum->n_modes != saddle->n_modes + 1)
        return fail(GPR_ERR_INVALID_ARG,
                    "gpr_htst_ln_prefactor needs the minimum half to have "
                    "exactly one more real mode than the saddle half");
    if (minimum->omega_scale != saddle->omega_scale)
        return fail(GPR_ERR_UNIT_MISMATCH,
                    "gpr_htst_ln_prefactor needs both halves computed with "
                    "the same omega_scale");
    const double value = minimum->ln_sum - saddle->ln_sum;
    const double spread = std::hypot(minimum->ln_sum_std, saddle->ln_sum_std);
    if (!std::isfinite(value) || !std::isfinite(spread))
        return fail(GPR_ERR_INVALID_ARG,
                    "gpr_htst_ln_prefactor: ln nu or its spread overflows "
                    "the double range");
    *ln_nu = value;
    if (ln_nu_std) *ln_nu_std = spread;
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_request_prefactor(const gpr_htst_options_t* options,
                          const double* masses, int n_masses)
{
    GPR_TRY
    gpr_htst_options_t parsed = gpr_htst_options_defaults();
    parsed.mode = GPR_HTST_SURROGATE;
    if (options) {
        if (const int bad = read_htst_options(__func__, options, parsed))
            return bad;
    }
    if ((masses == nullptr) != (n_masses == 0) || n_masses < 0 ||
        (masses && !normal_positive(masses, n_masses)))
        return fail(GPR_ERR_INVALID_ARG,
                    "gpr_request_prefactor: masses must be NULL with 0, or "
                    "n_masses positive normal values");
    htst::SearchRequest request;
    request.enabled = parsed.enabled != 0;
    request.mode = static_cast<htst::Mode>(parsed.mode);
    request.options = core_htst_options(parsed, masses, n_masses);
    htst::searchRequest() = std::move(request);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_search_prefactor(int point, gpr_htst_half_t* half,
                         double* frequencies_out, int* measured_out,
                         int n_coords)
{
    GPR_TRY
    return read_stored_half(__func__, stored_halves(htst::lastSearchHalves()),
                            point, half, frequencies_out, measured_out,
                            n_coords);
    GPR_CATCH
}

int gpr_search_prefactor_checked(int point, gpr_htst_half_t* half,
                                 double* frequencies_out,
                                 size_t frequencies_len, int* measured_out,
                                 size_t measured_len, int n_coords)
{
    if (const int bad = reject_negative_coords(__func__, n_coords)) return bad;
    const long long extent = n_coords > 0 ? n_coords : -1;
    GPR_CHECK_EXTENT("frequencies_out", frequencies_out, frequencies_len,
                     extent);
    GPR_CHECK_EXTENT("measured_out", measured_out, measured_len, extent);
    return gpr_search_prefactor(point, half, frequencies_out, measured_out,
                                n_coords);
}

int gpr_neb_result_prefactor(gpr_neb_t result, int point, gpr_htst_half_t* half,
                             double* frequencies_out, int* measured_out,
                             int n_coords)
{
    GPR_TRY
    if (const int live = guard_neb(__func__, result)) return live;
    return read_stored_half(__func__, result->prefactor, point, half,
                            frequencies_out, measured_out, n_coords);
    GPR_CATCH
}

int gpr_neb_result_prefactor_checked(gpr_neb_t result, int point,
                                     gpr_htst_half_t* half,
                                     double* frequencies_out,
                                     size_t frequencies_len, int* measured_out,
                                     size_t measured_len, int n_coords)
{
    if (const int live = guard_neb(__func__, result)) return live;
    if (const int bad = reject_negative_coords(__func__, n_coords)) return bad;
    const long long extent = n_coords > 0 ? n_coords : -1;
    GPR_CHECK_EXTENT("frequencies_out", frequencies_out, frequencies_len,
                     extent);
    GPR_CHECK_EXTENT("measured_out", measured_out, measured_len, extent);
    return gpr_neb_result_prefactor(result, point, half, frequencies_out,
                                    measured_out, n_coords);
}

// ======================================================================
// Section 6e: Free-energy surrogate
// ======================================================================

static int guard_fes(const char* function, gpr_fes_t fes)
{
    if (!fes) return fail_in(function, GPR_ERR_NULL_HANDLE);
    if (handle_is_live(live_handles().fes, fes)) return GPR_SUCCESS;
    const std::string message =
        std::string(function) + ": fes handle is not live";
    return fail(GPR_ERR_NULL_HANDLE, message.c_str());
}

}  // extern "C"

// The first min(out_size, sizeof(T)) bytes of defaults, with struct_size set
// to that count.
template <class T>
static int init_size_prefixed(const char* function, T* out,
                              std::size_t out_size, T defaults)
{
    if (!out || out_size < sizeof(std::size_t)) {
        const std::string message =
            std::string(function) +
            ": out must hold at least its struct_size field";
        return fail(GPR_ERR_INVALID_ARG, message.c_str());
    }
    const std::size_t shared = std::min(out_size, sizeof(T));
    defaults.struct_size = shared;
    std::memcpy(out, &defaults, shared);
    return GPR_SUCCESS;
}

// The caller's first struct_size bytes over the defaults.
template <class T>
static T read_size_prefixed(const T& in, T defaults)
{
    std::memcpy(&defaults, &in, std::min(in.struct_size, sizeof(T)));
    defaults.struct_size = sizeof(T);
    return defaults;
}

extern "C" {

static gpr_fes_config_t fes_config_defaults()
{
    gpr_fes_config_t config{};
    config.struct_size = sizeof(config);
    config.kernel = GPR_BQ_KERNEL_SE;
    config.ard = 0;
    return config;
}

static gpr_fes_rate_config_t fes_rate_config_defaults()
{
    gpr_fes_rate_config_t config{};
    config.struct_size = sizeof(config);
    config.posterior_samples = 2048;
    config.seed = 0;
    config.beta = 0.0;
    config.credible_mass = 0.95;
    config.saddle_tolerance = 1e-6;
    return config;
}

int gpr_fes_config_init(gpr_fes_config_t* out, size_t out_size)
{
    GPR_TRY
    return init_size_prefixed(__func__, out, out_size, fes_config_defaults());
    GPR_CATCH
}

int gpr_fes_rate_config_init(gpr_fes_rate_config_t* out, size_t out_size)
{
    GPR_TRY
    return init_size_prefixed(__func__, out, out_size,
                              fes_rate_config_defaults());
    GPR_CATCH
}

gpr_fes_t gpr_fes_create(int dimension, const gpr_model_config_t* model_config,
                         const gpr_fes_config_t* fes_config,
                         const double* grad_noise_var,
                         size_t grad_noise_var_len)
{
    GPR_TRY
    if (grad_noise_var != nullptr) {
        if (dimension <= 0 ||
            grad_noise_var_len != static_cast<std::size_t>(dimension)) {
            fail(GPR_ERR_INVALID_ARG,
                 "gpr_fes_create: grad_noise_var needs one entry per "
                 "dimension");
            return nullptr;
        }
    } else if (grad_noise_var_len != 0) {
        fail(GPR_ERR_INVALID_ARG,
             "gpr_fes_create: grad_noise_var is NULL with a nonzero length");
        return nullptr;
    }
    const gpr_model_config_t model =
        model_config != nullptr ? *model_config : gpr_model_config_defaults();
    if (fes_config != nullptr && fes_config->struct_size < sizeof(size_t)) {
        fail(GPR_ERR_INVALID_ARG,
             "gpr_fes_create: fes_config->struct_size is not set");
        return nullptr;
    }
    const gpr_fes_config_t fes =
        fes_config != nullptr
            ? read_size_prefixed(*fes_config, fes_config_defaults())
            : fes_config_defaults();
    if (dimension <= 0 || (fes.ard != 0 && fes.ard != 1) ||
        model.optim_alg != GPR_OPT_SCG) {
        fail(GPR_ERR_INVALID_ARG,
             "gpr_fes_create: dimension must be positive, ard 0 or 1 and "
             "optim_alg GPR_OPT_SCG");
        return nullptr;
    }
    if (fes.kernel != GPR_BQ_KERNEL_SE) {
        fail(GPR_ERR_UNSUPPORTED,
             "gpr_fes_create: only the squared-exponential kernel is "
             "supported");
        return nullptr;
    }
    if (model.const_sigma2 != 0.0 || model.use_zbl_prior_mean != 0 ||
        model.use_ff_prior_mean != 0) {
        fail(GPR_ERR_UNSUPPORTED,
             "gpr_fes_create: const_sigma2 and the ZBL and force-field "
             "prior means are not supported");
        return nullptr;
    }
    gpr::bo::FreeEnergySurrogateConfig config;
    config.ard = fes.ard == 1;
    config.noise_variance = model.sigma2;
    config.jitter_variance = model.jitter_sigma2;
    config.signal_variance = model.magn_sigma2;
    config.max_iter = model.max_iter;
    config.tol_func = model.tol_func;
    config.tol_sol = model.tol_sol;
    config.report_level = model.report_level;
    if (grad_noise_var != nullptr) {
        config.gradient_noise_variance =
            Eigen::Map<const Eigen::VectorXd>(grad_noise_var, dimension);
    }
    auto result = std::make_unique<gpr_fes_s>();
    result->model =
        std::make_unique<gpr::bo::FreeEnergySurrogate>(dimension, config);
    return publish_handle(live_handles().fes, std::move(result));
    GPR_CATCH_NULL
}

void gpr_fes_destroy(gpr_fes_t fes)
{
    clear_non_oracle_error();
    if (!fes) return;
    destroy_retired(__func__, "fes", fes,
                    retire_handle(live_handles().fes, fes));
}

int gpr_fes_dimension(gpr_fes_t fes)
{
    if (!usable_or_null(__func__, "fes", live_handles().fes, fes)) return 0;
    return fes->model->dimension();
}

int gpr_fes_n_observations(gpr_fes_t fes)
{
    if (!usable_or_null(__func__, "fes", live_handles().fes, fes)) return 0;
    return fes->model->observationCount();
}

int gpr_fes_noise_from_weights_checked(const double* weights,
                                       size_t weights_len,
                                       double reference_variance,
                                       double min_relative_weight,
                                       double* noise_var_out,
                                       size_t noise_var_len, int n_obs)
{
    GPR_TRY
    const long long count = n_obs > 0 ? n_obs : -1;
    GPR_CHECK_EXTENT("weights", weights, weights_len, count);
    GPR_CHECK_EXTENT("noise_var_out", noise_var_out, noise_var_len, count);
    if (!weights || !noise_var_out || n_obs <= 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    const Eigen::VectorXd noise = gpr::bo::freeEnergyNoiseFromWeights(
        Eigen::Map<const Eigen::VectorXd>(weights, n_obs), reference_variance,
        min_relative_weight);
    std::copy(noise.data(), noise.data() + n_obs, noise_var_out);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_fes_train_checked(gpr_fes_t fes, const double* s, size_t s_len,
                          const double* F, size_t F_len,
                          const double* F_noise_var, size_t F_noise_var_len,
                          const double* grad_F, size_t grad_F_len,
                          const double* grad_noise_var,
                          size_t grad_noise_var_len,
                          const uint8_t* grad_present, size_t grad_present_len,
                          int n_obs, int dimension)
{
    GPR_TRY
    const long long grid = extent_product(n_obs, dimension);
    const long long rows = n_obs > 0 ? n_obs : -1;
    GPR_CHECK_EXTENT("s", s, s_len, grid);
    GPR_CHECK_EXTENT("F", F, F_len, rows);
    if (F_noise_var != nullptr) {
        GPR_CHECK_EXTENT("F_noise_var", F_noise_var, F_noise_var_len, rows);
    } else if (F_noise_var_len != 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    const bool no_gradients = grad_F == nullptr && grad_F_len == 0 &&
                              grad_noise_var == nullptr &&
                              grad_noise_var_len == 0 &&
                              grad_present == nullptr && grad_present_len == 0;
    if (!no_gradients) {
        if (!grad_F || !grad_noise_var || !grad_present) {
            return fail(GPR_ERR_INVALID_ARG,
                        "gpr_fes_train_checked: grad_F, grad_noise_var and "
                        "grad_present are all given or all NULL with length 0");
        }
        GPR_CHECK_EXTENT("grad_F", grad_F, grad_F_len, grid);
        GPR_CHECK_EXTENT("grad_noise_var", grad_noise_var, grad_noise_var_len,
                         grid);
        if (rows >= 0 &&
            grad_present_len < static_cast<unsigned long long>(rows)) {
            const std::string message =
                "gpr_fes_train_checked: grad_present holds " +
                std::to_string(grad_present_len) +
                " flags but the call reads " + std::to_string(rows);
            return fail(GPR_ERR_INVALID_ARG, message.c_str());
        }
    }
    if (const int live = guard_fes(__func__, fes)) return live;
    if (!s || !F || n_obs <= 0 || dimension != fes->model->dimension()) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    gpr::bo::FreeEnergyObservations observations;
    observations.points = bq_matrix(s, n_obs, dimension);
    observations.values = Eigen::Map<const Eigen::VectorXd>(F, n_obs);
    observations.value_noise =
        F_noise_var != nullptr
            ? Eigen::VectorXd(
                  Eigen::Map<const Eigen::VectorXd>(F_noise_var, n_obs))
            : Eigen::VectorXd::Zero(n_obs);
    if (!no_gradients) {
        observations.gradient_present.resize(static_cast<std::size_t>(n_obs));
        observations.gradients = Eigen::MatrixXd::Zero(n_obs, dimension);
        observations.gradient_noise = Eigen::MatrixXd::Zero(n_obs, dimension);
        for (int i = 0; i < n_obs; ++i) {
            if (grad_present[i] > 1) {
                return fail(GPR_ERR_INVALID_ARG,
                            "gpr_fes_train_checked: grad_present flags must "
                            "be 0 or 1");
            }
            observations.gradient_present[static_cast<std::size_t>(i)] =
                grad_present[i] == 1;
            if (grad_present[i] == 0) continue;
            const std::size_t offset = static_cast<std::size_t>(i) *
                                       static_cast<std::size_t>(dimension);
            observations.gradients.row(i) =
                Eigen::Map<const Eigen::RowVectorXd>(grad_F + offset,
                                                     dimension);
            observations.gradient_noise.row(i) =
                Eigen::Map<const Eigen::RowVectorXd>(grad_noise_var + offset,
                                                     dimension);
        }
    }
    fes->model->train(observations);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_fes_predict_batch_checked(gpr_fes_t fes, const double* s_query,
                                  size_t s_query_len, double* F_out,
                                  size_t F_len, double* grad_F_out,
                                  size_t grad_F_len, double* var_F_out,
                                  size_t var_F_len, int n_queries,
                                  int dimension)
{
    GPR_TRY
    const long long grid = extent_product(n_queries, dimension);
    const long long rows = n_queries > 0 ? n_queries : -1;
    GPR_CHECK_EXTENT("s_query", s_query, s_query_len, grid);
    GPR_CHECK_EXTENT("F_out", F_out, F_len, rows);
    if (grad_F_out != nullptr) {
        GPR_CHECK_EXTENT("grad_F_out", grad_F_out, grad_F_len, grid);
    } else if (grad_F_len != 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (var_F_out != nullptr) {
        GPR_CHECK_EXTENT("var_F_out", var_F_out, var_F_len, rows);
    } else if (var_F_len != 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (const int live = guard_fes(__func__, fes)) return live;
    if (!fes->model->trained()) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!s_query || !F_out || n_queries <= 0 ||
        dimension != fes->model->dimension() || !all_finite(s_query, grid)) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    Eigen::VectorXd means;
    Eigen::MatrixXd gradients;
    Eigen::VectorXd variances;
    fes->model->predict(bq_matrix(s_query, n_queries, dimension), means,
                        grad_F_out != nullptr ? &gradients : nullptr,
                        var_F_out != nullptr ? &variances : nullptr);
    std::copy(means.data(), means.data() + n_queries, F_out);
    if (grad_F_out != nullptr) {
        bq_row_major_view(grad_F_out, n_queries, dimension) = gradients;
    }
    if (var_F_out != nullptr) {
        std::copy(variances.data(), variances.data() + n_queries, var_F_out);
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_fes_rate_path_checked(gpr_fes_t fes, const double* path,
                              size_t path_len, int n_path, int dimension,
                              int reactant_index, int product_index,
                              const double* diffusion, size_t diffusion_len,
                              const gpr_fes_rate_config_t* config,
                              gpr_fes_rate_report_t* report)
{
    GPR_TRY
    const long long grid = extent_product(n_path, dimension);
    GPR_CHECK_EXTENT("path", path, path_len, grid);
    if (!diffusion || dimension <= 0 ||
        diffusion_len != static_cast<std::size_t>(dimension)) {
        return fail(GPR_ERR_INVALID_ARG,
                    "gpr_fes_rate_path_checked: diffusion needs one entry "
                    "per dimension");
    }
    if (const int live = guard_fes(__func__, fes)) return live;
    if (!fes->model->trained()) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!path || !config || !report || n_path <= 0 ||
        dimension != fes->model->dimension() || !all_finite(path, grid) ||
        config->struct_size < sizeof(size_t) ||
        report->struct_size < sizeof(size_t)) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    const gpr_fes_rate_config_t settings =
        read_size_prefixed(*config, fes_rate_config_defaults());
    gpr::bo::KramersRateConfig rate;
    rate.posterior_samples = settings.posterior_samples;
    rate.seed = settings.seed;
    rate.beta = settings.beta;
    rate.diffusion = Eigen::Map<const Eigen::VectorXd>(diffusion, dimension);
    rate.credible_mass = settings.credible_mass;
    rate.saddle_tolerance = settings.saddle_tolerance;
    const gpr::bo::KramersRateSummary summary =
        fes->model->pathRate(bq_matrix(path, n_path, dimension), reactant_index,
                             product_index, rate);
    gpr_fes_rate_report_t result{};
    result.struct_size = std::min(report->struct_size, sizeof(result));
    result.barrier_mean = summary.barrier_mean;
    result.barrier_std = summary.barrier_std;
    result.barrier_lower = summary.barrier_lower;
    result.barrier_upper = summary.barrier_upper;
    result.prefactor_mean = summary.prefactor_mean;
    result.prefactor_std = summary.prefactor_std;
    result.rate_mean = summary.rate_mean;
    result.rate_std = summary.rate_std;
    result.rate_lower = summary.rate_lower;
    result.rate_upper = summary.rate_upper;
    result.samples_requested = summary.samples_requested;
    result.samples_accepted = summary.samples_accepted;
    result.saddle_gradient_norm = summary.saddle_gradient_norm;
    std::memcpy(report, &result, std::min(report->struct_size, sizeof(result)));
    return GPR_SUCCESS;
    GPR_CATCH
}

// ======================================================================
// Section 7: Hyperparameter Access
// ======================================================================

int gpr_model_n_lengthscales(gpr_model_t model)
{
    if (!usable_or_null(__func__, "model", live_handles().models, model) ||
        !model->initialized)
        return 0;
    try {
        auto& sexpat = model->model->getSexpAtCovarianceFunction();
        return static_cast<int>(sexpat.getLengthScaleRef().size());
    } catch (...) {
        return 0;
    }
}

int gpr_model_get_lengthscales(gpr_model_t model, double* out)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->initialized || !out) return GPR_FAIL(GPR_ERR_INVALID_ARG);

    auto& sexpat = model->model->getSexpAtCovarianceFunction();
    auto& ls = sexpat.getLengthScaleRef();
    for (Eigen::Index i = 0; i < ls.size(); ++i) {
        out[i] = *(ls.data() + i);
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_set_lengthscales(gpr_model_t model, const double* values,
                               int n_values)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->initialized || !values || n_values <= 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }

    auto& sexpat = model->model->getSexpAtCovarianceFunction();
    auto& ls = sexpat.getLengthScaleRef();
    if (n_values != static_cast<int>(ls.size())) {
        return fail(GPR_ERR_INVALID_ARG,
                    "n_values does not match number of lengthscales");
    }
    for (int i = 0; i < n_values; ++i) {
        *(ls.data() + i) = values[i];
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_get_magn_sigma2(gpr_model_t model, double* out)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->initialized || !out) return GPR_FAIL(GPR_ERR_INVALID_ARG);

    auto& sexpat = model->model->getSexpAtCovarianceFunction();
    *out = sexpat.getMagnSigma2();
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_set_magn_sigma2(gpr_model_t model, double value)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->initialized) return GPR_FAIL(GPR_ERR_INVALID_ARG);

    auto& sexpat = model->model->getSexpAtCovarianceFunction();
    sexpat.setMagnSigma2(value);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_get_sigma2(gpr_model_t model, double* out)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->initialized || !out) return GPR_FAIL(GPR_ERR_INVALID_ARG);

    *out = model->model->getSigma2();
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_set_sigma2(gpr_model_t model, double value)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->initialized) return GPR_FAIL(GPR_ERR_INVALID_ARG);

    const gpr::Observation* observations =
        model->trained ? &model->training_data : nullptr;
    const auto update =
        model->model->setLikelihoodNoiseVariance(value, observations);
    if (update == gpr::GaussianProcessRegression::
                      LikelihoodNoiseVarianceUpdate::Invalid) {
        return fail(GPR_ERR_INVALID_ARG,
                    "sigma2 must be finite and greater than zero");
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_set_rff_features(gpr_model_t model, int n_features,
                               double force_tol_fraction)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->initialized) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (model->type == GPR_MODEL_TP && n_features != 0) {
        return fail(GPR_ERR_INVALID_ARG,
                    "rff features are only supported for GP models");
    }
    if (n_features == -1) {
        model->model->enableRFFFeatureSelection(force_tol_fraction);
    } else if (n_features < 0) {
        return fail(GPR_ERR_INVALID_ARG,
                    "rff feature count must be -1 (auto), 0, or positive");
    } else {
        model->model->setRFFFeaturesRequested(n_features);
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_set_rigid_null_deflation(gpr_model_t model, int enabled)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->initialized) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (enabled != 0 && enabled != 1) {
        return fail(GPR_ERR_INVALID_ARG,
                    "rigid_null_deflation enabled must be 0 or 1");
    }
    if (model->type == GPR_MODEL_TP && enabled != 0) {
        return fail(GPR_ERR_INVALID_ARG,
                    "rigid_null_deflation is only supported for GP models");
    }
#ifdef GPR_LINALG_SCALAPACK
    if (enabled != 0) {
        return fail(
            GPR_ERR_UNSUPPORTED,
            "rigid_null_deflation is not supported on ScaLAPACK builds");
    }
#endif
    const bool enable_flag = enabled != 0;
    const bool was_enabled = model->model->rigidNullDeflationEnabled();
    model->model->setRigidNullDeflation(enable_flag);
    if (enable_flag != was_enabled) {
        model->trained = false;
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_get_rigid_null_deflation(gpr_model_t model, int* out)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->initialized || !out) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    *out = model->model->rigidNullDeflationEnabled() ? 1 : 0;
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_set_fit_rows(gpr_model_t model, int rows)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->initialized) {
        return fail(GPR_ERR_INVALID_ARG,
                    "model not initialized; call gpr_model_init first");
    }
    if (rows < 0) {
        return fail(GPR_ERR_INVALID_ARG,
                    "fit rows must be 0 (every observation) or positive");
    }
    model->model->setOptimizationSubsetHistory(rows);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_get_fit_rows(gpr_model_t model, int* out)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->initialized || !out) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    // The class stores "every row" as the largest int.
    const int rows = model->model->getOptimizationSubsetHistory();
    *out = rows == std::numeric_limits<int>::max() ? 0 : rows;
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_get_rff_selection(gpr_model_t model, gpr_rff_selection_t* out)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->initialized || !out) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    const gpr::RFFFeatureSelection report = model->model->rffFeatureSelection();
    out->accepted = report.accepted ? 1 : 0;
    out->deferred = report.deferred ? 1 : 0;
    out->automatic = model->model->rffFeatureSelectionAuto() ? 1 : 0;
    out->features = report.features;
    out->start_features = report.start_features;
    out->limit_features = report.limit_features;
    out->fit_geometries = report.fit_geometries;
    out->holdout_geometries = report.holdout_geometries;
    out->full_geometries = report.full_geometries;
    out->cartesian_dimension = report.cartesian_dimension;
    out->joint_rows = report.joint_rows;
    out->force_tol_fraction = report.force_tol_fraction;
    out->force_convergence_tolerance = report.force_convergence_tolerance;
    out->energy_tolerance = report.energy_tolerance;
    out->force_tolerance = report.force_tolerance;
    out->energy_noise = report.energy_noise;
    out->gradient_noise = report.gradient_noise;
    out->max_energy_error = report.max_energy_error;
    out->max_force_error = report.max_force_error;
    out->max_energy_oracle_error = report.max_energy_oracle_error;
    out->max_force_oracle_error = report.max_force_oracle_error;
    out->exact_energy_oracle_error = report.exact_energy_oracle_error;
    out->exact_force_oracle_error = report.exact_force_oracle_error;
    out->exact_gram_bytes = static_cast<long long>(report.exact_gram_bytes);
    out->memory_cap_bytes = static_cast<long long>(report.memory_cap_bytes);
    out->full_gram_bytes = static_cast<long long>(report.full_gram_bytes);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_get_jitter(gpr_model_t model, double* out)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->initialized || !out) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    *out = model->model->getJitterSigma2();
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_set_hssvd_backend(gpr_model_t model, int selection)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->initialized) {
        return fail(GPR_ERR_INVALID_ARG,
                    "model not initialized; call gpr_model_init first");
    }
    if (selection != GPR_HSSVD_BACKEND_DEFAULT &&
        selection != GPR_HSSVD_BACKEND_HSSVD &&
        selection != GPR_HSSVD_BACKEND_CHOLESKY) {
        return fail(GPR_ERR_INVALID_ARG,
                    "hssvd backend must be GPR_HSSVD_BACKEND_DEFAULT, "
                    "GPR_HSSVD_BACKEND_HSSVD or GPR_HSSVD_BACKEND_CHOLESKY");
    }
    model->hssvd_backend = selection;
    // A trained posterior keeps its solver until the next training call.
    if (!model->trained) apply_selected_hssvd_backend(model);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_get_hssvd_backend(gpr_model_t model, int* out)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->initialized) {
        return fail(GPR_ERR_INVALID_ARG,
                    "model not initialized; call gpr_model_init first");
    }
    if (!out) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    *out = model->hssvd_backend;
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_n_observations(gpr_model_t model)
{
    if (!usable_or_null(__func__, "model", live_handles().models, model) ||
        !model->trained)
        return 0;
    return static_cast<int>(model->training_data.R.rows());
}

int gpr_model_get_alpha(gpr_model_t model, double* out, int n)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->trained) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!out || n <= 0) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    // The documented length is the joint energy-gradient row count, not the
    // stored vector. A random-feature replacement leaves that vector empty,
    // and comparing the capacity with the empty length accepted every
    // positive buffer and copied nothing.
    const long long rows = model->training_data.R.rows();
    const long long cols = model->n_coords;
    if (rows <= 0 || cols <= 0 ||
        rows > std::numeric_limits<long long>::max() / (cols + 1)) {
        return fail(GPR_ERR_SIZE_LIMIT,
                    "posterior weight vector exceeds the capacity type");
    }
    const long long need = rows * (cols + 1);
    if (static_cast<long long>(n) < need) {
        return fail(GPR_ERR_INVALID_ARG,
                    "output buffer is smaller than n_obs * (1 + n_coords)");
    }
    const auto& alpha = model->model->getAlpha();
    if (static_cast<long long>(alpha.size()) != need) {
        return fail(GPR_ERR_UNSUPPORTED,
                    "exact posterior weights of length n_obs * (1 + n_coords) "
                    "are not stored");
    }
    std::memcpy(out, alpha.data(),
                static_cast<std::size_t>(need) * sizeof(double));
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_model_tp_prefactor(gpr_model_t model, double* out)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (model->type != GPR_MODEL_TP) {
        return fail(GPR_ERR_INVALID_ARG,
                    "tp_prefactor only valid for TP models");
    }
    if (!model->trained) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (!out) return GPR_FAIL(GPR_ERR_INVALID_ARG);

    auto* tp =
        dynamic_cast<gpr::StudentTProcessRegression*>(model->model.get());
    if (!tp) return GPR_FAIL(GPR_ERR_INTERNAL);
    *out = tp->getTPPrefactor();
    return GPR_SUCCESS;
    GPR_CATCH
}

// ======================================================================
// Section 7b: Potential Wrapper
// ======================================================================

gpr_potential_t gpr_potential_from_force_with_uncertainty(
    gpr_force_with_uncertainty_fn fn, void* user_data)
{
    GPR_TRY
    if (!fn) {
        (void)fail(GPR_ERR_INVALID_ARG, "null force-with-uncertainty callback");
        return nullptr;
    }
    auto failed = make_oracle_flag();
    auto pot = std::make_unique<gpr_potential_s>(
        pot::PotentialWrapper::from_force_with_uncertainty(
            [fn, user_data, failed](
                long N, const double* R, const int* aNrs, double* F, double* U,
                double* energy_noise_rms, double* force_noise_rms,
                const double* box) {
                fn(N, R, aNrs, F, U, energy_noise_rms, force_noise_rms, box,
                   user_data);
                if (N > std::numeric_limits<long>::max() / 3 ||
                    N < std::numeric_limits<long>::min() / 3)
                    throw_oracle_failure(failed, "atom count overflows");
                if ((U && !std::isfinite(*U)) || (F && !all_finite(F, 3 * N)))
                    throw_oracle_failure(failed, "non-finite energy or force");
            }),
        failed);
    return publish_handle(live_handles().potentials, std::move(pot));
    GPR_CATCH_NULL
}

gpr_potential_t gpr_potential_from_force(gpr_force_fn fn, void* user_data)
{
    GPR_TRY
    if (!fn) {
        (void)fail(GPR_ERR_INVALID_ARG, "null force callback");
        return nullptr;
    }
    auto failed = make_oracle_flag();
    auto pot = std::make_unique<gpr_potential_s>(
        make_force_wrapper(fn, user_data, failed), failed);
    return publish_handle(live_handles().potentials, std::move(pot));
    GPR_CATCH_NULL
}

namespace {

std::map<std::string, std::string> parameter_text(const char* text)
{
    std::map<std::string, std::string> fields;
    if (text == nullptr) return fields;
    std::string token;
    const auto store = [&] {
        if (token.empty()) return;
        const auto split = token.find('=');
        if (split == std::string::npos || split == 0)
            throw std::invalid_argument("potential parameter '" + token +
                                        "' needs key=value");
        fields[token.substr(0, split)] = token.substr(split + 1);
        token.clear();
    };
    for (const char* cursor = text; *cursor != '\0'; ++cursor) {
        const char c = *cursor;
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == ',' ||
            c == ';')
            store();
        else
            token.push_back(c);
    }
    store();
    return fields;
}

std::string field_or(const std::map<std::string, std::string>& fields,
                     const char* key)
{
    const auto found = fields.find(key);
    return found == fields.end() ? std::string() : found->second;
}

}  // namespace

gpr_potential_t gpr_potential_from_name(const char* name,
                                        const char* parameters)
{
    GPR_TRY
    if (name == nullptr || name[0] == '\0') {
        (void)fail(GPR_ERR_INVALID_ARG, "potential name is empty");
        return nullptr;
    }
    const auto fields = parameter_text(parameters);
    const std::string library = field_or(fields, "library");
    const std::string params_path = field_or(fields, "params_path");
    const std::string oracle = field_or(fields, "oracle");
    const bool plugin = !library.empty() || !params_path.empty();
    const pot::OraclePathChoice choice =
        pot::selectOraclePath(oracle, name, plugin);
    if (choice.engine) {
        pot::EngineRequest request;
        request.potential = name;
        request.library = library;
        request.params_path = params_path;
        request.engine_dir = field_or(fields, "engine_dir");
        const std::string device = field_or(fields, "device");
        if (!device.empty()) request.device = device;
        const std::string model = field_or(fields, "model_path");
        request.model_path = !model.empty() ? model : field_or(fields, "model");
        std::string error;
        auto engine = pot::openEngine(request, error);
        if (!engine) {
            if (error.empty()) error = "engine failed to load";
            (void)fail(GPR_ERR_UNSUPPORTED, error.c_str());
            return nullptr;
        }
        auto failed = make_oracle_flag();
        auto handle = std::make_unique<gpr_potential_s>(
            pot::EnginePotential::wrap(
                std::shared_ptr<pot::EnginePotential>(std::move(engine))),
            failed);
        return publish_handle(live_handles().potentials, std::move(handle));
    }
    pot::RgpotRequest request;
    request.potential = name;
    request.parameters = fields;
    auto made = pot::makeRgpotPotential(request);
    auto failed = make_oracle_flag();
    auto handle = std::make_unique<gpr_potential_s>(
        pot::PotentialWrapper::from_rgpot(
            std::shared_ptr<rgpot::PotentialBase>(std::move(made))),
        failed);
    return publish_handle(live_handles().potentials, std::move(handle));
    GPR_CATCH_NULL
}

void gpr_potential_destroy(gpr_potential_t pot)
{
    clear_non_oracle_error();
    if (!pot) return;
    destroy_retired(__func__, "potential", pot,
                    retire_handle(live_handles().potentials, pot));
}

int gpr_potential_force(gpr_potential_t pot, long n_atoms, const double* R,
                        const int* atomic_nrs, double* F, double* energy,
                        double* energy_noise_rms, const double* box)
{
    GPR_TRY
    if (!pot) return fail(GPR_ERR_NULL_HANDLE, "null potential handle");
    if (!handle_is_live(live_handles().potentials, pot)) {
        return fail(GPR_ERR_NULL_HANDLE,
                    "gpr_potential_force: potential handle is not live");
    }
    if (n_atoms <= 0 || n_atoms > std::numeric_limits<long>::max() / 3 || !R ||
        !atomic_nrs || !F || !energy || !box || !all_finite(R, 3 * n_atoms) ||
        !all_finite(box, 9)) {
        return fail(GPR_ERR_INVALID_ARG,
                    "gpr_potential_force needs a positive n_atoms whose "
                    "3 * n_atoms fits, finite R and box, and non-null R, "
                    "atomic_nrs, F, energy and box");
    }
    run_search(pot->failed, [&] {
        pot->wrapper.force(n_atoms, R, atomic_nrs, F, energy, energy_noise_rms,
                           box);
    });
    if (!std::isfinite(*energy) || !all_finite(F, 3 * n_atoms)) {
        return fail(GPR_ERR_ORACLE,
                    "gpr_potential_force: non-finite energy or force");
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_potential_force_with_uncertainty(gpr_potential_t pot, long n_atoms,
                                         const double* R, const int* atomic_nrs,
                                         double* F, double* energy,
                                         double* energy_noise_rms,
                                         double* force_noise_rms,
                                         const double* box)
{
    GPR_TRY
    if (!pot) return fail(GPR_ERR_NULL_HANDLE, "null potential handle");
    if (!handle_is_live(live_handles().potentials, pot)) {
        return fail(GPR_ERR_NULL_HANDLE,
                    "gpr_potential_force_with_uncertainty: potential handle "
                    "is not live");
    }
    if (n_atoms <= 0 || n_atoms > std::numeric_limits<long>::max() / 3 || !R ||
        !atomic_nrs || !F || !energy || !box || !all_finite(R, 3 * n_atoms) ||
        !all_finite(box, 9)) {
        return fail(GPR_ERR_INVALID_ARG,
                    "gpr_potential_force_with_uncertainty needs a positive "
                    "n_atoms whose 3 * n_atoms fits, finite R and box, and "
                    "non-null R, atomic_nrs, F, energy and box");
    }
    run_search(pot->failed, [&] {
        pot->wrapper.forceWithUncertainty(n_atoms, R, atomic_nrs, F, energy,
                                          energy_noise_rms, force_noise_rms,
                                          box);
    });
    if (!std::isfinite(*energy) || !all_finite(F, 3 * n_atoms)) {
        return fail(GPR_ERR_ORACLE,
                    "gpr_potential_force_with_uncertainty: non-finite energy "
                    "or force");
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

// ======================================================================
// Section 8: Dimer Search
// ======================================================================

static gpr_dimer_stop_t dimer_stop(atmd::DimerRelaxationTerminationReason r)
{
    using R = atmd::DimerRelaxationTerminationReason;
    switch (r) {
        case R::ForceConverged:
            return GPR_DIMER_STOP_FORCE_CONVERGED;
        case R::MeasuredNonDescent:
            return GPR_DIMER_STOP_MEASURED_NON_DESCENT;
        case R::DegenerateProbe:
            return GPR_DIMER_STOP_DEGENERATE_PROBE;
        case R::MeasuredIndexZero:
            return GPR_DIMER_STOP_MEASURED_INDEX_ZERO;
        case R::UninformativeRotation:
            return GPR_DIMER_STOP_UNINFORMATIVE_ROTATION;
        case R::AlignmentLoss:
            return GPR_DIMER_STOP_ALIGNMENT_LOSS;
        case R::PhaseBudget:
            return GPR_DIMER_STOP_ITERATION_BUDGET;
        case R::InteratomicCollapse:
            return GPR_DIMER_STOP_INTERATOMIC_COLLAPSE;
        case R::InvalidAtomsConfiguration:
            return GPR_DIMER_STOP_INVALID_ATOMS;
        case R::OracleBudget:
            return GPR_DIMER_STOP_ORACLE_BUDGET;
        case R::WallClockLimit:
            break;
        case R::InvalidParameters:
            return GPR_DIMER_STOP_INVALID_PARAMETERS;
        case R::UncertifiedForceStop:
            return GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP;
        // Only the burst of a band stops for this reason.
        case R::MeasuredHigherOrder:
        case R::Unspecified:
            break;
    }
    return GPR_DIMER_STOP_UNSPECIFIED;
}

namespace {
/// A gpr_retain_rows_fn as the TrainingPolicy row selection.
class CallbackRetainPolicy : public gpr::policy::TrainingPolicy {
public:
    CallbackRetainPolicy(gpr_retain_rows_fn fn, void* user_data)
        : fn_(fn), user_data_(user_data)
    {
    }
    std::vector<int> retain_training_rows(
        const std::vector<Eigen::VectorXd>& rows) const override
    {
        const int n = static_cast<int>(rows.size());
        std::vector<int> all(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i)
            all[static_cast<std::size_t>(i)] = i;
        if (n == 0 || fn_ == nullptr) return all;
        const int d = static_cast<int>(rows.front().size());
        std::vector<double> positions(static_cast<std::size_t>(n) *
                                      static_cast<std::size_t>(d));
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < d; ++k)
                positions[static_cast<std::size_t>(i) *
                              static_cast<std::size_t>(d) +
                          static_cast<std::size_t>(k)] =
                    rows[static_cast<std::size_t>(i)](k);
        std::vector<int> keep(static_cast<std::size_t>(n), 0);
        int n_keep = 0;
        if (fn_(n, d, positions.data(), keep.data(), &n_keep, user_data_) !=
                0 ||
            n_keep < 0 || n_keep > n)
            return all;
        keep.resize(static_cast<std::size_t>(n_keep));
        return keep;
    }

private:
    gpr_retain_rows_fn fn_;
    void* user_data_;
};
}  // namespace

static int gpr_dimer_search_impl(
    pot::PotentialWrapper wrapper, gpr_atoms_t atoms, const double* R_init,
    const double* orient_init, const gpr_dimer_config_t* config,
    const double* R_obs, const double* E_obs, const double* G_obs,
    int n_init_obs, double* R_saddle, double* E_saddle, double* orient_out,
    gpr_dimer_report_t& report, const gpr_training_config_t* training = nullptr)
{
    int n_total = atoms->n_total;
    int n_moving = atoms->n_moving;
    if (n_total <= 0 || n_moving < 0 || n_moving > n_total ||
        n_total > std::numeric_limits<int>::max() / 3) {
        return fail(GPR_ERR_INVALID_ARG,
                    "dimer search atoms have no usable coordinate count");
    }
    int n_coords_mov = 3 * n_moving;

    // A config that skipped gpr_dimer_config_defaults() has a zero dimer
    // separation: the two images coincide and no search is defined.
    if (!(config->dimer_sep > 0.0) || !std::isfinite(config->dimer_sep)) {
        return fail(GPR_ERR_INVALID_ARG,
                    "dimer_sep must be finite and positive; start from "
                    "gpr_dimer_config_defaults()");
    }
    double orient_norm2 = 0.0;
    for (int i = 0; i < n_total; ++i) {
        const bool is_frozen = atoms->config.is_frozen.size() > 0 &&
                               atoms->config.is_frozen(0, i) == FROZEN_ATOM;
        if (is_frozen) continue;
        for (int d = 0; d < 3; ++d) {
            const double component = orient_init[3 * i + d];
            orient_norm2 += component * component;
        }
    }
    if (!all_finite(R_init, 3 * n_total) || !all_finite(config->cell, 9) ||
        !std::isfinite(orient_norm2) || !(orient_norm2 > 0.0)) {
        return fail(GPR_ERR_INVALID_ARG,
                    "R_init and cell must be finite and orient_init must "
                    "have a finite non-zero moving orientation");
    }
    // A dimer does not compute harmonic halves. Drop a previous search's
    // thread-local halves once this search is actually going to run.
    htst::lastSearchHalves() = {};

    // Unflagged gprd, then the fields the caller set. Method names,
    // sigma2, the SCG tolerances and the priors are not on the C struct
    // and stay on the shared block.
    gpr::InputParameters params;
    gpr::applyGprdDimerDefaults(params);
    apply_dimer_config(params, *config);

    // Build initial observation (midpoint)
    gpr::Observation mid_obs;
    mid_obs.R.resize(1, n_coords_mov);
    // Extract moving atom coords from R_init
    {
        int idx = 0;
        for (int i = 0; i < n_total; ++i) {
            bool is_frozen = atoms->config.is_frozen.size() > 0 &&
                             atoms->config.is_frozen(0, i) == FROZEN_ATOM;
            if (!is_frozen) {
                for (int d = 0; d < 3; ++d) {
                    mid_obs.R(0, idx++) = R_init[3 * i + d];
                }
            }
        }
    }
    // The midpoint carries a geometry and no measurement: the search
    // evaluates it. A zero energy and force here would read as a measured
    // stationary point.
    mid_obs.E.resize(0, 1);
    mid_obs.G.resize(0, n_coords_mov);

    // Initial orientation (extract moving atoms)
    gpr::Coord orient_coord;
    orient_coord.resize(1, n_coords_mov);
    {
        int idx = 0;
        for (int i = 0; i < n_total; ++i) {
            bool is_frozen = atoms->config.is_frozen.size() > 0 &&
                             atoms->config.is_frozen(0, i) == FROZEN_ATOM;
            if (!is_frozen) {
                for (int d = 0; d < 3; ++d) {
                    orient_coord(0, idx++) = orient_init[3 * i + d];
                }
            }
        }
    }

    // Initial observations
    gpr::Observation init_obs;
    if (n_init_obs > 0 && R_obs && E_obs && G_obs) {
        init_obs.R = Eigen::Map<const gpr::FieldMatrixd>(R_obs, n_init_obs,
                                                         n_coords_mov);
        init_obs.E.resize(n_init_obs, 1);
        for (int i = 0; i < n_init_obs; ++i)
            init_obs.E(i, 0) = E_obs[i];
        init_obs.G = Eigen::Map<const gpr::FieldMatrixd>(G_obs, n_init_obs,
                                                         n_coords_mov);
    } else {
        init_obs.R.resize(0, n_coords_mov);
        init_obs.E.resize(0, 1);
        init_obs.G.resize(0, n_coords_mov);
    }

    gpr::AtomsConfiguration atoms_config = search_atoms_config(*atoms, R_init);

    // Create and run dimer
    atmd::AtomicDimer dimer;
    dimer.initialize(params, init_obs, mid_obs, orient_coord, atoms_config);
    if (training != nullptr) {
        dimer.setMaxObservations(
            static_cast<gpr::Index_t>(training->max_observations));
        if (training->retain_rows != nullptr)
            dimer.setTrainingPolicy(std::make_shared<CallbackRetainPolicy>(
                training->retain_rows, training->retain_user_data));
    }

    // Apply uncertainty-quantification mode + variance-gate config
    // from the C-API caller. All default to MAP / no-gate which is
    // bit-identical to main; setting them is opt-in.
    if (auto* gpr = dimer.getGPRModel()) {
        switch (config->uncertainty_mode) {
            case 1:
                gpr->setUncertaintyMode(gpr::UncertaintyMode::BMA);
                break;
            case 2:
                gpr->setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
                break;
            case 3:
                gpr->setUncertaintyMode(gpr::UncertaintyMode::EB);
                break;
            case 4:
                gpr->setUncertaintyMode(gpr::UncertaintyMode::SVGD);
                break;
            case 5:
                gpr->setUncertaintyMode(gpr::UncertaintyMode::LAPLACE_SLICE);
                // LAPLACE_SLICE-only flags: PSIS sampler, deterministic
                // axial grid, INLA-Delta analytical variance. All
                // independent toggles; the production-validated
                // combination is use_psis_laplace=1 + use_delta_method=1
                // (INLA-Delta variance), which auto-enables the relative
                // gate at 1e-5 below.
                gpr->setUsePsisLaplace(config->use_psis_laplace != 0);
                gpr->setUsePsisDeterministicGrid(
                    config->use_psis_deterministic != 0);
                gpr->setUseDeltaMethod(config->use_delta_method != 0);
                break;
            case 0:
            default:
                gpr->setUncertaintyMode(gpr::UncertaintyMode::MAP);
        }
        gpr->setUseZBLPriorMean(config->use_zbl_prior_mean != 0);
        gpr->setUseFFPriorMean(config->use_ff_prior_mean != 0);
    }
    if (config->variance_accept_tau > 0.0) {
        dimer.setVarianceAcceptTau(config->variance_accept_tau);
    }
    if (config->variance_accept_tau_relative > 0.0) {
        dimer.setVarianceAcceptTauRelative(
            config->variance_accept_tau_relative);
    } else if (config->variance_accept_tau_relative <= 0.0 &&
               config->variance_accept_tau <= 0.0 &&
               config->uncertainty_mode == 5 &&
               (config->use_psis_laplace != 0 ||
                config->use_delta_method != 0)) {
        // Auto-enable the variance gate at the bench-validated value
        // of 1e-5 whenever a laplace-slice arm with a calibrated
        // variance estimator is selected (PSIS importance sampling
        // OR the analytical delta-method); the PSIS arm gets the same
        // gate by parity with the delta arm.
        // Caller opts out by setting variance_accept_tau_relative to
        // a small positive number (e.g. 1e-12) to leave the gate
        // numerically off.
        dimer.setVarianceAcceptTauRelative(1.0e-5);
    }
    if (report.max_oracle_calls > 0)
        dimer.setMaxOracleCalls(report.max_oracle_calls);
    // A force stop is a saddle only when its index stencil measures one
    // negative mode. A positive certificate_step sets the stencil's
    // displacement; 0 keeps the library step.
    if (std::isfinite(report.certificate_step) && report.certificate_step > 0.0)
        dimer.setForceStopCertificateStep(report.certificate_step);
    if (config != nullptr)
        dimer.setVibrationalStencil(
            vibrational_stencil_from_config(config->vibrational_stencil));

    dimer.execute(wrapper);
    const int certificate_calls = dimer.getForceStopCertificateCalls();

    const auto reason = dimer.getRelaxationTerminationReason();
    if (reason ==
        atmd::DimerRelaxationTerminationReason::InvalidAtomsConfiguration)
        return fail(GPR_ERR_INVALID_ARG,
                    "the atoms configuration has no moving-atom set");
    if (reason == atmd::DimerRelaxationTerminationReason::InvalidParameters)
        return fail(GPR_ERR_INVALID_ARG,
                    "the dimer parameters cannot define a dimer");

    // Extract results
    auto final_coord = dimer.getFinalCoordOfMidPoint();
    *E_saddle = dimer.getFinalEnergy();

    // Map moving coords back to full coords while preserving the frozen atoms
    // at their caller-provided positions.
    if (R_saddle) {
        // Start from the input geometry so frozen atoms stay unchanged.
        std::memcpy(R_saddle, R_init, 3 * n_total * sizeof(double));
        // Overwrite moving atoms
        int idx = 0;
        for (int i = 0; i < n_total; ++i) {
            bool is_frozen = atoms->config.is_frozen.size() > 0 &&
                             atoms->config.is_frozen(0, i) == FROZEN_ATOM;
            if (!is_frozen) {
                for (int d = 0; d < 3; ++d) {
                    R_saddle[3 * i + d] = final_coord(idx++);
                }
            }
        }
    }

    if (orient_out) {
        auto& final_orient = dimer.getFinalOrientation();
        std::memset(orient_out, 0, 3 * n_total * sizeof(double));
        int idx = 0;
        for (int i = 0; i < n_total; ++i) {
            bool is_frozen = atoms->config.is_frozen.size() > 0 &&
                             atoms->config.is_frozen(0, i) == FROZEN_ATOM;
            if (!is_frozen) {
                for (int d = 0; d < 3; ++d) {
                    orient_out[3 * i + d] = final_orient(0, idx++);
                }
            }
        }
    }

    report.converged = dimer.getConverged() ? 1 : 0;
    report.stop = dimer_stop(reason);
    report.curvature = dimer.getFinalCurvature();
    report.final_force_norm = dimer.getFinalForceNormForConvergence();
    report.n_force_calls =
        static_cast<long>(dimer.getTotalForceCalls()) - certificate_calls;
    report.n_certificate_calls = certificate_calls;
    report.certified = dimer.getForceStopCertified() ? 1 : 0;
    report.n_gp_calls = static_cast<long>(dimer.getTotalGPRForceCalls());
    report.n_iterations = static_cast<long>(dimer.getIterations());
    const auto zero_level = dimer.getEnergyZeroLevel();
    report.energy_zero_level = zero_level.size() > 0 ? zero_level(0, 0) : 0.0;
    return GPR_SUCCESS;
}

// The legacy entry points report through optional scalars.
static void copy_legacy_dimer_outputs(const gpr_dimer_report_t& report,
                                      double* curvature, int* n_force_calls,
                                      int* n_gp_calls)
{
    if (curvature) *curvature = report.curvature;
    if (n_force_calls) *n_force_calls = static_cast<int>(report.n_force_calls);
    if (n_gp_calls) *n_gp_calls = static_cast<int>(report.n_gp_calls);
}

static constexpr const char* kDimerNullArgs =
    "dimer search needs non-null potential, atoms, R_init, orient_init, "
    "config, R_saddle and E_saddle";

int gpr_dimer_search(gpr_force_fn force_fn, void* user_data, gpr_atoms_t atoms,
                     const double* R_init, const double* orient_init,
                     const gpr_dimer_config_t* config, const double* R_obs,
                     const double* E_obs, const double* G_obs, int n_init_obs,
                     double* R_saddle, double* E_saddle, double* orient_out,
                     double* curvature, int* n_force_calls, int* n_gp_calls)
{
    GPR_TRY
    if (const int dead = reject_dead_atoms(__func__, atoms)) return dead;
    if (!force_fn || !atoms || !R_init || !orient_init || !config ||
        !R_saddle || !E_saddle)
        return fail(GPR_ERR_INVALID_ARG, kDimerNullArgs);

    auto failed = make_oracle_flag();
    auto wrapper = make_force_wrapper(force_fn, user_data, failed);
    gpr_dimer_report_t report{};
    report.struct_size = sizeof(report);
    const int status = run_search(failed, [&] {
        return gpr_dimer_search_impl(
            std::move(wrapper), atoms, R_init, orient_init, config, R_obs,
            E_obs, G_obs, n_init_obs, R_saddle, E_saddle, orient_out, report);
    });
    copy_legacy_dimer_outputs(report, curvature, n_force_calls, n_gp_calls);
    return status;
    GPR_CATCH
}

int gpr_dimer_search_report(gpr_potential_t pot, gpr_atoms_t atoms,
                            const double* R_init, const double* orient_init,
                            const gpr_dimer_config_t* config,
                            const double* R_obs, const double* E_obs,
                            const double* G_obs, int n_init_obs,
                            double* R_saddle, double* E_saddle,
                            double* orient_out, gpr_dimer_report_t* report)
{
    GPR_TRY
    if (const int dead = reject_dead_atoms(__func__, atoms)) return dead;
    if (const int dead = reject_dead_potential(__func__, pot)) return dead;
    if (!pot || !atoms || !R_init || !orient_init || !config || !R_saddle ||
        !E_saddle)
        return fail(GPR_ERR_INVALID_ARG, kDimerNullArgs);
    if (!report || report->struct_size < offsetof(gpr_dimer_report_t, stop) +
                                             sizeof(gpr_dimer_stop_t))
        return fail(GPR_ERR_INVALID_ARG,
                    "report must be set with struct_size = "
                    "sizeof(gpr_dimer_report_t)");

    // Copy in the fields the caller's struct carries, run on a full local
    // struct, and copy back only what fits the caller's size.
    gpr_dimer_report_t local{};
    const std::size_t shared = std::min(report->struct_size, sizeof(local));
    std::memcpy(&local, report, shared);
    local.struct_size = sizeof(local);
    const int status = run_search(pot->failed, [&] {
        return gpr_dimer_search_impl(pot->wrapper, atoms, R_init, orient_init,
                                     config, R_obs, E_obs, G_obs, n_init_obs,
                                     R_saddle, E_saddle, orient_out, local);
    });
    local.struct_size = report->struct_size;
    std::memcpy(report, &local, shared);
    return status;
    GPR_CATCH
}

gpr_training_config_t gpr_training_config_defaults(void)
{
    gpr_training_config_t config{};
    config.struct_size = sizeof(config);
    config.max_observations = 0;
    config.retain_rows = nullptr;
    config.retain_user_data = nullptr;
    return config;
}

int gpr_dimer_search_training(gpr_potential_t pot, gpr_atoms_t atoms,
                              const double* R_init, const double* orient_init,
                              const gpr_dimer_config_t* config,
                              const gpr_training_config_t* training,
                              const double* R_obs, const double* E_obs,
                              const double* G_obs, int n_init_obs,
                              double* R_saddle, double* E_saddle,
                              double* orient_out, gpr_dimer_report_t* report)
{
    GPR_TRY
    if (const int dead = reject_dead_atoms(__func__, atoms)) return dead;
    if (const int dead = reject_dead_potential(__func__, pot)) return dead;
    if (!pot || !atoms || !R_init || !orient_init || !config || !R_saddle ||
        !E_saddle)
        return fail(GPR_ERR_INVALID_ARG, kDimerNullArgs);
    if (!report || report->struct_size < offsetof(gpr_dimer_report_t, stop) +
                                             sizeof(gpr_dimer_stop_t))
        return fail(GPR_ERR_INVALID_ARG,
                    "report must be set with struct_size = "
                    "sizeof(gpr_dimer_report_t)");
    // The fields of the caller's training struct that fit; the rest keep
    // their defaults.
    gpr_training_config_t bound = gpr_training_config_defaults();
    if (training != nullptr) {
        if (training->struct_size <
            offsetof(gpr_training_config_t, max_observations) + sizeof(int))
            return fail(GPR_ERR_INVALID_ARG,
                        "training must be set with struct_size = "
                        "sizeof(gpr_training_config_t)");
        const std::size_t shared =
            std::min(training->struct_size, sizeof(bound));
        std::memcpy(&bound, training, shared);
        bound.struct_size = sizeof(bound);
        if (bound.max_observations < 0)
            return fail(GPR_ERR_INVALID_ARG,
                        "training max_observations must be non-negative");
    }
    gpr_dimer_report_t local{};
    const std::size_t shared = std::min(report->struct_size, sizeof(local));
    std::memcpy(&local, report, shared);
    local.struct_size = sizeof(local);
    const int status = run_search(pot->failed, [&] {
        return gpr_dimer_search_impl(pot->wrapper, atoms, R_init, orient_init,
                                     config, R_obs, E_obs, G_obs, n_init_obs,
                                     R_saddle, E_saddle, orient_out, local,
                                     training == nullptr ? nullptr : &bound);
    });
    local.struct_size = report->struct_size;
    std::memcpy(report, &local, shared);
    return status;
    GPR_CATCH
}

int gpr_dimer_search_potential(gpr_potential_t pot, gpr_atoms_t atoms,
                               const double* R_init, const double* orient_init,
                               const gpr_dimer_config_t* config,
                               const double* R_obs, const double* E_obs,
                               const double* G_obs, int n_init_obs,
                               double* R_saddle, double* E_saddle,
                               double* orient_out, double* curvature,
                               int* n_force_calls, int* n_gp_calls)
{
    GPR_TRY
    if (const int dead = reject_dead_atoms(__func__, atoms)) return dead;
    if (const int dead = reject_dead_potential(__func__, pot)) return dead;
    if (!pot || !atoms || !R_init || !orient_init || !config || !R_saddle ||
        !E_saddle)
        return fail(GPR_ERR_INVALID_ARG, kDimerNullArgs);

    gpr_dimer_report_t report{};
    report.struct_size = sizeof(report);
    const int status = run_search(pot->failed, [&] {
        return gpr_dimer_search_impl(pot->wrapper, atoms, R_init, orient_init,
                                     config, R_obs, E_obs, G_obs, n_init_obs,
                                     R_saddle, E_saddle, orient_out, report);
    });
    copy_legacy_dimer_outputs(report, curvature, n_force_calls, n_gp_calls);
    return status;
    GPR_CATCH
}

// ======================================================================
// Section 9: NEB Search
// ======================================================================

static void consume_neb_request(gpr::neb::GPNEBConfig& neb_cfg);

static void apply_c_neb_config(const gpr_neb_config_t* config,
                               gpr::neb::GPNEBConfig& neb_cfg)
{
    if (!std::isfinite(config->conv_tol) ||
        !std::isfinite(config->spring_constant) ||
        !std::isfinite(config->inner_step_size)) {
        throw std::invalid_argument(
            "conv_tol, spring_constant and inner_step_size must be finite");
    }
    neb_cfg.mode = static_cast<gpr::neb::NEBMode>(config->mode);
    neb_cfg.conv_tol = config->conv_tol;
    neb_cfg.max_outer_iter = config->max_outer_iter;
    neb_cfg.max_inner_iter = config->max_inner_iter;
    neb_cfg.inner_step_size = config->inner_step_size;
    neb_cfg.spring_constant = config->spring_constant;
    neb_cfg.climbing_image = (config->climbing_image != 0);
    neb_cfg.ci_activation_tol = config->ci_activation_tol;
    neb_cfg.n_atoms = config->n_atoms;
    neb_cfg.use_idpp = (config->use_idpp != 0);
    neb_cfg.acquisition =
        static_cast<gpr::neb::AcquisitionType>(config->acquisition);
    neb_cfg.ucb_kappa = config->ucb_kappa;
    neb_cfg.evals_per_iter = config->evals_per_iter;
    neb_cfg.use_triplet = (config->use_triplet != 0);
    neb_cfg.seed = config->seed;
    neb_cfg.verbose = (config->verbose != 0);
    /* A GP mode on the high-level entry is handled before this copy: the
     * caller builds an all-moving atoms handle and calls the GP entry.
     * The cast from the plain C enums to the C++ scoped enums relies on
     * the value layouts being identical, which is enforced by the comments
     * next to the enum decls in this header. */
    neb_cfg.uncertainty_mode =
        static_cast<gpr::UncertaintyMode>(config->uncertainty_mode);
    neb_cfg.use_psis_laplace = (config->use_psis_laplace != 0);
    neb_cfg.use_psis_deterministic = (config->use_psis_deterministic != 0);
    neb_cfg.use_delta_method = (config->use_delta_method != 0);
    neb_cfg.use_zbl_prior_mean = (config->use_zbl_prior_mean != 0);
    neb_cfg.use_ff_prior_mean = (config->use_ff_prior_mean != 0);
    if (config->rff_features < -1) {
        throw std::invalid_argument(
            "rff feature count must be -1 (auto), 0, or positive");
    }
    neb_cfg.rff_features = config->rff_features;
    /* The C struct has no fraction field. -1 selects with the derived
     * fraction; a fixed count ignores the fraction. */
    neb_cfg.rff_force_tol_fraction = 0.0;
    neb_cfg.scalapack_block_size = config->scalapack_block_size;
    neb_cfg.scalapack_nprow = config->scalapack_nprow;
    // A C caller can store an integer this enumeration does not name.
    // Passing the member by value would load it as the enumeration, which
    // is undefined here, so the object representation is copied into an int.
    int hyperparameter_mode = 0;
    static_assert(
        sizeof(config->hyperparameter_mode) == sizeof(hyperparameter_mode),
        "the hyperparameter mode is an int-sized enumeration");
    std::memcpy(&hyperparameter_mode, &config->hyperparameter_mode,
                sizeof(hyperparameter_mode));
    if (hyperparameter_mode < GPR_HOPT_SCG ||
        hyperparameter_mode > GPR_HOPT_RGMIN_OPT) {
        throw std::invalid_argument("unknown hyperparameter mode");
    }
    neb_cfg.hyperparameter_mode =
        static_cast<gpr::HyperparameterOptimizationMode>(hyperparameter_mode);
    // rgmin:lbfgs is RGMIN_OPT with the L-BFGS method selected. A pending
    // gpr_neb_request_rgmin_method replaces that default and is consumed
    // with the rest of the thread-local request below.
    if (hyperparameter_mode == GPR_HOPT_RGMIN_OPT &&
        !g_neb_request.rgmin_method_set) {
        neb_cfg.rgmin_method = RGMIN_LBFGS;
        neb_cfg.rgmin_method_set = true;
    }
    neb_cfg.hyperparameter_objective =
        static_cast<gpr::HyperparameterObjectiveMode>(
            config->hyperparameter_objective);
    neb_cfg.max_inner_iter_gp = config->max_inner_iter_gp;
    neb_cfg.inner_conv_tol = config->inner_conv_tol;
    neb_cfg.trust_metric =
        static_cast<DistanceMetricType>(config->trust_metric);
    neb_cfg.use_adaptive_trust = (config->use_adaptive_trust != 0);
    neb_cfg.trust_radius = config->trust_radius;
    neb_cfg.trust_adaptive_A = config->trust_adaptive_A;
    neb_cfg.trust_adaptive_floor = config->trust_adaptive_floor;
    neb_cfg.trust_t_min = config->trust_t_min;
    neb_cfg.trust_delta_explore = config->trust_delta_explore;
    neb_cfg.trust_half_life = config->trust_half_life;
    neb_cfg.trust_ratio_at_limit = config->trust_ratio_at_limit;
    neb_cfg.lbfgs_max_move = config->lbfgs_max_move;
    neb_cfg.lbfgs_memory = config->lbfgs_memory;
    neb_cfg.lbfgs_inverse_curvature = config->lbfgs_inverse_curvature;
    neb_cfg.lbfgs_finite_difference = config->lbfgs_finite_difference;
    neb_cfg.lbfgs_auto_scale = (config->lbfgs_auto_scale != 0);
    neb_cfg.lbfgs_angle_reset = (config->lbfgs_angle_reset != 0);
    neb_cfg.lbfgs_distance_reset = (config->lbfgs_distance_reset != 0);
    neb_cfg.reparam_period = config->reparam_period;
    neb_cfg.reparam_tol = config->reparam_tol;
    consume_neb_request(neb_cfg);
}

static void apply_certificate_request(gpr::neb::GPNEBConfig& neb_cfg)
{
    if (g_neb_request.enable) {
        neb_cfg.force_stop_certificate = true;
        if (g_neb_request.step > 0.0)
            neb_cfg.ci_stencil_step = g_neb_request.step;
    }
}

static void apply_sidpp_request(gpr::neb::GPNEBConfig& neb_cfg)
{
    if (g_neb_request.use_sidpp >= 0)
        neb_cfg.use_sidpp = g_neb_request.use_sidpp != 0;
}

static void apply_vibrational_request(gpr::neb::GPNEBConfig& neb_cfg)
{
    if (g_neb_request.vibrational_stencil < 0) return;
    neb_cfg.vibrational_stencil =
        vibrational_stencil_from_config(g_neb_request.vibrational_stencil);
}

static void consume_neb_request(gpr::neb::GPNEBConfig& neb_cfg)
{
    apply_certificate_request(neb_cfg);
    apply_sidpp_request(neb_cfg);
    apply_vibrational_request(neb_cfg);
    if (g_neb_request.rgmin_method_set &&
        neb_cfg.hyperparameter_mode ==
            gpr::HyperparameterOptimizationMode::RGMIN_OPT) {
        neb_cfg.rgmin_method = g_neb_request.rgmin_method;
        neb_cfg.rgmin_method_set = true;
    }
    if (g_neb_request.restart_set)
        neb_cfg.restart_state_path = g_neb_request.restart;
    g_neb_request = {};
}

static bool is_gp_neb_mode(int mode)
{
    return mode == GPR_NEB_GP_AIE || mode == GPR_NEB_GP_OIE;
}

static bool is_local_neb_mode(int mode)
{
    return mode == GPR_NEB_GP_LOCAL;
}

static constexpr const char* kLocalModeEntry =
    "GPR_NEB_GP_LOCAL runs through gpr_neb_search_local or "
    "gpr_neb_search_local_potential";

static constexpr const char* kGpModeWithoutGp =
    "the GP modes GPR_NEB_GP_OIE and GPR_NEB_GP_AIE need atoms and GP "
    "settings; run them with gpr_neb_search_gp, gpr_neb_search_gp_potential "
    "or gpr_ocineb_search";

// A C oracle as a NEBOracle whose non-finite results throw. calls counts
// every evaluation.
static gpr::neb::NEBOracle make_c_neb_oracle(gpr_oracle_fn oracle,
                                             void* user_data, int n_coords,
                                             const OracleFlag& failed,
                                             const std::shared_ptr<long>& calls)
{
    return
        [oracle, user_data, n_coords, failed, calls](
            const Eigen::VectorXd& pos) -> std::pair<double, Eigen::VectorXd> {
            double e = 0.0;
            Eigen::VectorXd g(n_coords);
            ++*calls;
            oracle(n_coords, pos.data(), &e, g.data(), user_data);
            if (!std::isfinite(e) || !g.allFinite())
                throw_oracle_failure(failed, "non-finite energy or gradient");
            return {e, g};
        };
}

// Record the search only when an HTST estimate needs it. The gradient
// used to refine the estimate goes through the original counted callback
// without adding samples to the search record.
class BandPrefactor {
public:
    BandPrefactor(const htst::SearchRequest& request,
                  gpr::neb::NEBOracle& oracle, Eigen::Index size,
                  const BandLayout& layout = {})
        : request_(request)
    {
        if (!request.enabled) return;
        record_ = std::make_shared<htst::EvaluationRecord>();
        evaluate_ = std::move(oracle);
        oracle = [evaluate = evaluate_, record = record_, size,
                  layout](const Eigen::VectorXd& x) {
            auto value = evaluate(x);
            if (x.size() == size)
                record->add(x, value.first, value.second);
            else
                record->add(layout.pack(x), value.first,
                            layout.pack(value.second));
            return value;
        };
    }

    void store(gpr_neb_s& result, const Eigen::VectorXd& initial,
               const Eigen::VectorXd& final_state,
               const gpr::InputParameters& params,
               const gpr::AtomsConfiguration& atoms) const
    {
        const auto& neb = result.result;
        Eigen::VectorXd climbing;
        if (neb.path && neb.max_energy_image >= 0 &&
            neb.max_energy_image < neb.path->numImages())
            climbing = neb.path->image(neb.max_energy_image).positions;
        const auto gradient = [this](const Eigen::VectorXd& x) {
            return evaluate_(x).second;
        };
        const auto halves = htst::bandHalves(
            *record_, initial, final_state, climbing, neb.force_stop_positions,
            neb.force_stop_gradients, neb.force_stop_displacement, params,
            atoms, gradient, request_);
        result.prefactor = stored_halves(halves);
        htst::lastSearchHalves() = halves;
    }

private:
    const htst::SearchRequest& request_;
    gpr::neb::NEBOracle evaluate_;
    std::shared_ptr<htst::EvaluationRecord> record_;
};

static gpr_neb_t publish_band(std::unique_ptr<gpr_neb_s> result, long calls)
{
    result->callback_calls = calls;
    return publish_handle(live_handles().neb, std::move(result));
}

static gpr_neb_t run_c_neb_search(gpr::neb::NEBOracle cpp_oracle,
                                  const double* R_initial,
                                  const double* R_final, int n_coords,
                                  int n_images, const gpr_neb_config_t* config,
                                  const std::shared_ptr<long>& calls,
                                  const gpr::AtomsConfiguration* atoms)
{
    htst::lastSearchHalves() = {};
    gpr::neb::GPNEBConfig neb_cfg;
    apply_c_neb_config(config, neb_cfg);
    Eigen::VectorXd initial =
        Eigen::Map<const Eigen::VectorXd>(R_initial, n_coords);
    Eigen::VectorXd final_state =
        Eigen::Map<const Eigen::VectorXd>(R_final, n_coords);
    htst::SearchRequest request = htst::takeSearchRequest();
    // Without atoms (a 2D surface) no surrogate can be fitted; the search
    // runs and stores no halves.
    if (atoms == nullptr) request.enabled = false;
    if (request.enabled) htst::validateSearchRequest(request, *atoms, n_coords);
    BandPrefactor prefactor(request, cpp_oracle, initial.size());
    auto result = std::make_unique<gpr_neb_s>();
    result->result = gpr::neb::gpNEB(std::move(cpp_oracle), initial,
                                     final_state, n_images, neb_cfg);
    if (request.enabled)
        prefactor.store(*result, initial, final_state, htst::searchParameters(),
                        *atoms);
    return publish_band(std::move(result), *calls);
}

gpr_neb_t gpr_neb_search(gpr_oracle_fn oracle, void* user_data,
                         const double* R_initial, const double* R_final,
                         int n_coords, int n_images,
                         const gpr_neb_config_t* config)
{
    GPR_TRY
    const NebRequestScope request_scope;
    if (!oracle || !R_initial || !R_final || !config) {
        (void)fail(GPR_ERR_INVALID_ARG, "null argument to gpr_neb_search");
        return nullptr;
    }
    if (n_coords <= 0 || n_images <= 0) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "n_coords and n_images must be positive");
        return nullptr;
    }
    if (!all_finite(R_initial, n_coords) || !all_finite(R_final, n_coords)) {
        (void)fail(GPR_ERR_INVALID_ARG, "R_initial and R_final must be finite");
        return nullptr;
    }
    if (is_gp_neb_mode(config->mode)) {
        /* The default config is GPR_NEB_GP_OIE. A length that names atoms
         * runs that mode with every atom moving and the gprn GP settings.
         * A length that is not 3 times an atom count still has no atoms
         * to build the kernel on. */
        if (n_coords % 3 != 0) {
            (void)fail(GPR_ERR_INVALID_ARG, kGpModeWithoutGp);
            return nullptr;
        }
        gpr_atoms_t atoms = gpr_atoms_create_simple(n_coords / 3);
        if (!atoms) return nullptr;
        gpr_neb_t result =
            gpr_neb_search_gp(oracle, user_data, atoms, nullptr, R_initial,
                              R_final, n_coords, n_images, config);
        const int status_before_cleanup = gpr_last_status();
        const std::string error_before_cleanup = gpr_last_error();
        gpr_atoms_destroy(atoms);
        if (!result && status_before_cleanup != GPR_SUCCESS)
            (void)fail(status_before_cleanup, error_before_cleanup.c_str());
        return result;
    }
    if (is_local_neb_mode(config->mode)) {
        (void)fail(GPR_ERR_INVALID_ARG, kLocalModeEntry);
        return nullptr;
    }

    auto failed = make_oracle_flag();
    auto calls = std::make_shared<long>(0);
    std::optional<gpr::AtomsConfiguration> atom_config;
    if (n_coords % 3 == 0) {
        gpr_atoms_config_t atoms_cfg = gpr_atoms_simple(n_coords / 3);
        gpr_atoms_s atoms{make_atoms_config(&atoms_cfg),
                          n_coords / 3,
                          n_coords / 3,
                          1,
                          0.0,
                          false};
        atom_config = search_atoms_config(atoms, R_initial);
    }
    auto cpp_oracle =
        make_c_neb_oracle(oracle, user_data, n_coords, failed, calls);
    return run_search(failed, [&] {
        return run_c_neb_search(std::move(cpp_oracle), R_initial, R_final,
                                n_coords, n_images, config, calls,
                                atom_config ? &*atom_config : nullptr);
    });
    GPR_CATCH_NULL
}

gpr_neb_t gpr_neb_search_potential(gpr_potential_t pot, const int* atomic_nrs,
                                   const double* box, const double* R_initial,
                                   const double* R_final, int n_coords,
                                   int n_images, const gpr_neb_config_t* config)
{
    GPR_TRY
    const NebRequestScope request_scope;
    if (const int dead = reject_dead_potential(__func__, pot)) {
        (void)dead;
        return nullptr;
    }
    if (!pot || !atomic_nrs || !box || !R_initial || !R_final || !config) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "null argument to gpr_neb_search_potential");
        return nullptr;
    }
    if (n_coords <= 0 || n_coords % 3 != 0 || n_images <= 0) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "n_coords must be a positive multiple of 3");
        return nullptr;
    }
    if (!all_finite(box, 9) || !all_finite(R_initial, n_coords) ||
        !all_finite(R_final, n_coords)) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "box, R_initial and R_final must be finite");
        return nullptr;
    }
    if (is_gp_neb_mode(config->mode)) {
        const int n_atoms = n_coords / 3;
        const std::vector<int> atom_types = gpr::io::elementAtomTypes<int>(
            atomic_nrs, static_cast<std::size_t>(n_atoms));
        gpr_atoms_config_t atoms_cfg = gpr_atoms_simple(n_atoms);
        atoms_cfg.atom_types = atom_types.data();
        atoms_cfg.atomic_nrs = atomic_nrs;
        gpr_atoms_t atoms = gpr_atoms_create(&atoms_cfg);
        if (!atoms) return nullptr;
        gpr_neb_t result =
            gpr_neb_search_gp_potential(pot, atoms, box, nullptr, R_initial,
                                        R_final, n_coords, n_images, config);
        const int status_before_cleanup = gpr_last_status();
        const std::string error_before_cleanup = gpr_last_error();
        gpr_atoms_destroy(atoms);
        if (!result && status_before_cleanup != GPR_SUCCESS)
            (void)fail(status_before_cleanup, error_before_cleanup.c_str());
        return result;
    }
    if (is_local_neb_mode(config->mode)) {
        (void)fail(GPR_ERR_INVALID_ARG, kLocalModeEntry);
        return nullptr;
    }

    const int n_atoms = n_coords / 3;
    std::vector<int> z(atomic_nrs, atomic_nrs + n_atoms);
    std::array<double, 9> box_arr{};
    std::memcpy(box_arr.data(), box, sizeof(double) * 9);
    int oracle_calls = 0;
    auto factory = [wrapper = pot->wrapper]() { return wrapper; };
    auto lazy = gpr::neb::makeLazyPotentialOracle(
        std::move(factory), std::move(z), box_arr, oracle_calls);
    auto calls = std::make_shared<long>(0);
    gpr::neb::NEBOracle cpp_oracle = [lazy,
                                      calls](const Eigen::VectorXd& positions) {
        ++*calls;
        return lazy(positions);
    };
    gpr_atoms_config_t atoms_cfg = gpr_atoms_simple(n_atoms);
    atoms_cfg.atomic_nrs = atomic_nrs;
    gpr_atoms_s atoms{
        make_atoms_config(&atoms_cfg), n_atoms, n_atoms, 1, 0.0, true};
    gpr::AtomsConfiguration atom_config = search_atoms_config(atoms, R_initial);
    gpr::geometry::copyMicLattice(atom_config.cell, box_arr.data());
    return run_search(pot->failed, [&] {
        return run_c_neb_search(std::move(cpp_oracle), R_initial, R_final,
                                n_coords, n_images, config, calls,
                                &atom_config);
    });
    GPR_CATCH_NULL
}

static const char* resolve_local_configs(const gpr_neb_config_t* config,
                                         const gpr_local_band_config_t* local,
                                         gpr_neb_config_t& neb_store,
                                         gpr_local_band_config_t& local_store,
                                         const gpr_neb_config_t*& neb,
                                         const gpr_local_band_config_t*& loc)
{
    if (!config) {
        neb_store = gpr_neb_config_defaults();
        neb = &neb_store;
    } else {
        neb = config;
    }
    if (!local) {
        local_store = gpr_local_band_config_defaults();
        loc = &local_store;
    } else {
        loc = local;
    }
    if (!std::isfinite(loc->certificate_step) || loc->certificate_step < 0.0)
        return "certificate_step must be finite and non-negative";
    return nullptr;
}

// Atoms of an opted-in local or periodic band, in the coordinates the band
// minimizes. A missing atoms handle is one moving atom per three coordinates.
static gpr::AtomsConfiguration local_prefactor_atoms(const gpr_atoms_s* atoms,
                                                     const double* R_initial,
                                                     int n_coords,
                                                     const double* box)
{
    if (n_coords <= 0 || n_coords % 3 != 0)
        throw std::invalid_argument(
            "prefactor requests need coordinates for a whole number of atoms");
    // The band's own positions and cell, never the handle's: a descriptor
    // that carries reference positions or a cell from an earlier search
    // must not stand in for this band's R_initial and box.
    gpr::AtomsConfiguration cfg;
    if (atoms) {
        gpr_atoms_s reference = *atoms;
        reference.config.positions.resize(0, 0);
        cfg = search_atoms_config(reference, R_initial);
    } else {
        gpr_atoms_config_t simple = gpr_atoms_simple(n_coords / 3);
        gpr_atoms_s made{make_atoms_config(&simple),
                         n_coords / 3,
                         n_coords / 3,
                         1,
                         0.0,
                         false};
        cfg = search_atoms_config(made, R_initial);
    }
    std::fill(std::begin(cfg.cell), std::end(cfg.cell), 0.0);
    if (box) gpr::geometry::copyMicLattice(cfg.cell, box);
    return cfg;
}

// Shared body of the local-band entry points. full_oracle takes the
// coordinate length the caller passed. neb_cfg is complete, including
// the local knobs and the certificate request. An opted-in prefactor
// request records the band and stores halves the same way as the other
// band paths. A half that cannot be formed is stored with status
// Unavailable; the request is not dropped.
static gpr_neb_t run_configured_local_band(
    gpr::neb::NEBOracle full_oracle, const gpr_atoms_s* atoms,
    const double* box, const double* R_initial, const double* R_final,
    int n_coords, int n_images, gpr::neb::GPNEBConfig neb_cfg,
    const std::shared_ptr<long>& calls,
    const gpr::io::TrainedGpState* seed = nullptr)
{
    htst::lastSearchHalves() = {};
    if (box) neb_cfg.cell = gpr::geometry::micLattice(box);

    BandLayout layout;
    Eigen::VectorXd initial;
    Eigen::VectorXd final_state;
    if (!atoms) {
        neb_cfg.n_atoms = n_coords / 3;
        neb_cfg.moving_atoms.assign(static_cast<std::size_t>(neb_cfg.n_atoms),
                                    1);
        initial = Eigen::Map<const Eigen::VectorXd>(R_initial, n_coords);
        final_state = Eigen::Map<const Eigen::VectorXd>(R_final, n_coords);
    } else {
        const int n_total = atoms->n_total;
        const Eigen::VectorXd full_initial =
            Eigen::Map<const Eigen::VectorXd>(R_initial, 3 * n_total);
        const Eigen::VectorXd full_final =
            Eigen::Map<const Eigen::VectorXd>(R_final, 3 * n_total);
        std::vector<int> moving_numbers;
        std::vector<int> frozen_numbers;
        Eigen::VectorXd frozen_positions(3 * (n_total - atoms->n_moving));
        for (int i = 0, k = 0; i < n_total; ++i) {
            const int z = atoms->config.atomicNrs(0, i);
            if (atoms->config.is_frozen(0, i) == FROZEN_ATOM) {
                frozen_positions.segment<3>(3 * k++) =
                    full_initial.segment<3>(3 * i);
                frozen_numbers.push_back(z);
            } else {
                layout.moving_index.push_back(i);
                moving_numbers.push_back(z);
            }
        }
        if (atoms->n_moving == n_total) layout.moving_index.clear();
        layout.full_template = full_initial;
        neb_cfg.n_atoms = atoms->n_moving;
        neb_cfg.moving_atoms.assign(static_cast<std::size_t>(atoms->n_moving),
                                    1);
        if (atoms->has_atomic_nrs) {
            neb_cfg.atomic_numbers = moving_numbers;
            if (layout.packed()) {
                neb_cfg.frozen_positions = frozen_positions;
                neb_cfg.frozen_atomic_numbers = frozen_numbers;
            }
        }
        initial = layout.pack(full_initial);
        final_state = layout.pack(full_final);
    }

    gpr::neb::NEBOracle band_oracle = full_oracle;
    if (layout.packed()) {
        const Eigen::Index full_size =
            3 * static_cast<Eigen::Index>(atoms->n_total);
        band_oracle = [full_oracle, layout,
                       full_size](const Eigen::VectorXd& positions)
            -> std::pair<double, Eigen::VectorXd> {
            if (positions.size() == full_size) return full_oracle(positions);
            if (positions.size() !=
                3 * static_cast<Eigen::Index>(layout.moving_index.size()))
                throw std::invalid_argument(
                    "local band oracle: coordinates of neither the band nor "
                    "the full configuration");
            const auto evaluated = full_oracle(layout.unpack(positions));
            return {evaluated.first, layout.pack(evaluated.second)};
        };
    }

    const htst::SearchRequest request = htst::takeSearchRequest();
    htst::lastSearchHalves() = {};
    gpr::AtomsConfiguration prefactor_atoms;
    if (request.enabled) {
        if (initial.size() <= 0 || initial.size() % 3 != 0)
            throw std::invalid_argument(
                "prefactor requests need coordinates for a whole number of "
                "atoms");
        prefactor_atoms =
            local_prefactor_atoms(atoms, R_initial, n_coords, box);
        htst::validateSearchRequest(request, prefactor_atoms, initial.size());
    }
    BandPrefactor prefactor(request, band_oracle, initial.size(), layout);

    auto result = std::make_unique<gpr_neb_s>();
    result->gp_used = true;
    gpr::neb::ActiveLearningSession session;
    gpr::neb::ActiveLearningSession* session_ptr = nullptr;
    std::optional<gpr::io::TrainedGpState> restart_state;
    if (seed == nullptr && !neb_cfg.restart_state_path.empty()) {
        restart_state = gpr::io::loadTrainedGpState(
            gpr::io::resolveGpStatePath(neb_cfg.restart_state_path, true));
        seed = &restart_state.value();
    }
    if (seed != nullptr &&
        (seed->observations.R.rows() > 0 || seed->has_pair_kernel)) {
        gpr::io::seedSession(session, *seed, seed->has_pair_kernel,
                             initial.size());
        session_ptr = &session;
    }
    result->result =
        gpr::neb::gpNEB(std::move(band_oracle), initial, final_state, n_images,
                        neb_cfg, session_ptr);
    result->layout = std::move(layout);
    if (request.enabled)
        prefactor.store(*result, initial, final_state, htst::searchParameters(),
                        prefactor_atoms);
    return publish_band(std::move(result), *calls);
}

static gpr_neb_t run_c_local_band(gpr::neb::NEBOracle full_oracle,
                                  const gpr_atoms_s* atoms, const double* box,
                                  const double* R_initial,
                                  const double* R_final, int n_coords,
                                  int n_images, const gpr_neb_config_t* config,
                                  const gpr_local_band_config_t* local,
                                  const std::shared_ptr<long>& calls,
                                  const gpr::io::TrainedGpState* seed = nullptr)
{
    gpr::neb::GPNEBConfig neb_cfg;
    apply_c_neb_config(config, neb_cfg);
    apply_local_band_config(*local, neb_cfg);
    return run_configured_local_band(std::move(full_oracle), atoms, box,
                                     R_initial, R_final, n_coords, n_images,
                                     std::move(neb_cfg), calls, seed);
}

gpr_neb_t gpr_neb_search_local(gpr_oracle_fn oracle, void* user_data,
                               gpr_atoms_t atoms, const double* box,
                               const double* R_initial, const double* R_final,
                               int n_coords, int n_images,
                               const gpr_neb_config_t* config,
                               const gpr_local_band_config_t* local)
{
    GPR_TRY
    const NebRequestScope request_scope;
    if (reject_dead_atoms(__func__, atoms) != GPR_SUCCESS) return nullptr;
    if (!oracle || !R_initial || !R_final) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "gpr_neb_search_local needs a non-null oracle, R_initial "
                   "and R_final");
        return nullptr;
    }
    if (n_images <= 0 || n_coords <= 0 || n_coords % 3 != 0) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "n_coords must be a positive multiple of 3 and n_images "
                   "must be positive");
        return nullptr;
    }
    if (atoms && n_coords != 3 * atoms->n_total) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "n_coords must equal 3 * n_atoms_total of the atoms handle");
        return nullptr;
    }
    if (atoms && atoms->n_moving <= 0) {
        (void)fail(GPR_ERR_INVALID_ARG, "the atoms handle has no moving atom");
        return nullptr;
    }
    if (!all_finite(R_initial, n_coords) || !all_finite(R_final, n_coords)) {
        (void)fail(GPR_ERR_INVALID_ARG, "R_initial and R_final must be finite");
        return nullptr;
    }
    gpr_neb_config_t neb_store;
    gpr_local_band_config_t local_store;
    const gpr_neb_config_t* neb = nullptr;
    const gpr_local_band_config_t* loc = nullptr;
    if (const char* error = resolve_local_configs(config, local, neb_store,
                                                  local_store, neb, loc)) {
        (void)fail(GPR_ERR_INVALID_ARG, error);
        return nullptr;
    }
    auto failed = make_oracle_flag();
    auto calls = std::make_shared<long>(0);
    auto cpp_oracle =
        make_c_neb_oracle(oracle, user_data, n_coords, failed, calls);
    return run_search(failed, [&] {
        return run_c_local_band(std::move(cpp_oracle), atoms, box, R_initial,
                                R_final, n_coords, n_images, neb, loc, calls);
    });
    GPR_CATCH_NULL
}

gpr_neb_t gpr_neb_search_local_potential(
    gpr_potential_t pot, const int* atomic_nrs, const double* box,
    gpr_atoms_t atoms, const double* R_initial, const double* R_final,
    int n_coords, int n_images, const gpr_neb_config_t* config,
    const gpr_local_band_config_t* local)
{
    GPR_TRY
    const NebRequestScope request_scope;
    if (reject_dead_atoms(__func__, atoms) != GPR_SUCCESS) return nullptr;
    if (reject_dead_potential(__func__, pot) != GPR_SUCCESS) return nullptr;
    if (!pot || !R_initial || !R_final) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "gpr_neb_search_local_potential needs a non-null potential, "
                   "R_initial and R_final");
        return nullptr;
    }
    if (!atoms && !atomic_nrs) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "gpr_neb_search_local_potential needs atomic numbers");
        return nullptr;
    }
    if (n_images <= 0 || n_coords <= 0 || n_coords % 3 != 0) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "n_coords must be a positive multiple of 3 and n_images "
                   "must be positive");
        return nullptr;
    }
    if (atoms && n_coords != 3 * atoms->n_total) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "n_coords must equal 3 * n_atoms_total of the atoms handle");
        return nullptr;
    }
    if (atoms && atoms->n_moving <= 0) {
        (void)fail(GPR_ERR_INVALID_ARG, "the atoms handle has no moving atom");
        return nullptr;
    }
    if (!all_finite(R_initial, n_coords) || !all_finite(R_final, n_coords)) {
        (void)fail(GPR_ERR_INVALID_ARG, "R_initial and R_final must be finite");
        return nullptr;
    }
    gpr_neb_config_t neb_store;
    gpr_local_band_config_t local_store;
    const gpr_neb_config_t* neb = nullptr;
    const gpr_local_band_config_t* loc = nullptr;
    if (const char* error = resolve_local_configs(config, local, neb_store,
                                                  local_store, neb, loc)) {
        (void)fail(GPR_ERR_INVALID_ARG, error);
        return nullptr;
    }

    const int n_atoms = n_coords / 3;
    std::vector<int> z;
    if (atoms && atoms->has_atomic_nrs) {
        z.resize(static_cast<std::size_t>(atoms->n_total));
        for (int i = 0; i < atoms->n_total; ++i)
            z[static_cast<std::size_t>(i)] = atoms->config.atomicNrs(0, i);
    } else if (atomic_nrs) {
        z.assign(atomic_nrs, atomic_nrs + n_atoms);
    } else {
        z.assign(static_cast<std::size_t>(n_atoms), 1);
    }
    std::array<double, 9> box_arr{};
    if (box) std::memcpy(box_arr.data(), box, sizeof(double) * 9);
    int oracle_calls = 0;
    auto factory = [wrapper = pot->wrapper]() { return wrapper; };
    auto lazy = gpr::neb::makeLazyPotentialOracle(
        std::move(factory), std::move(z), box_arr, oracle_calls);
    auto calls = std::make_shared<long>(0);
    gpr::neb::NEBOracle cpp_oracle = [lazy,
                                      calls](const Eigen::VectorXd& positions) {
        ++*calls;
        return lazy(positions);
    };
    return run_search(pot->failed, [&] {
        return run_c_local_band(std::move(cpp_oracle), atoms, box, R_initial,
                                R_final, n_coords, n_images, neb, loc, calls);
    });
    GPR_CATCH_NULL
}

static const char* check_periodic_band(const gpr_periodic_band_config_t& band)
{
    if (!std::isfinite(band.fmax) || !(band.fmax > 0.0))
        return "fmax must be finite and positive";
    if (band.steps < 1) return "steps must be at least 1";
    if (!std::isfinite(band.spring_constant) || !(band.spring_constant > 0.0))
        return "spring_constant must be finite and positive";
    if (!std::isfinite(band.max_move) || !(band.max_move > 0.0))
        return "max_move must be finite and positive";
    if (band.initial < GPR_PERIODIC_BAND_LINEAR ||
        band.initial > GPR_PERIODIC_BAND_SIDPP)
        return "initial must be linear, idpp or sidpp";
    if (band.convergence_norm < -1 || band.convergence_norm > GPR_NORM_MAX_ATOM)
        return "convergence_norm must be -1 or a gpr_conv_norm_t";
    return nullptr;
}

static void apply_periodic_band_config(const gpr_periodic_band_config_t& band,
                                       gpr::neb::GPNEBConfig& cfg)
{
    cfg.conv_tol = band.fmax;
    cfg.max_outer_iter = band.steps;
    cfg.spring_constant = band.spring_constant;
    cfg.spring_constant_min = band.spring_constant;
    cfg.climbing_image = band.climb != 0;
    cfg.lbfgs_max_move = band.max_move;
    /* use_sidpp only chooses the IDPP algorithm. The kernel builds either
     * path when use_idpp is set, so SIDPP sets both and linear sets neither.
     * The explicit initial is the only source: gpr_neb_request_sidpp has no
     * effect on a periodic band. */
    cfg.use_idpp = band.initial == GPR_PERIODIC_BAND_IDPP ||
                   band.initial == GPR_PERIODIC_BAND_SIDPP;
    cfg.use_sidpp = band.initial == GPR_PERIODIC_BAND_SIDPP;
    cfg.seed = band.seed;
    cfg.verbose = band.verbose != 0;
    if (band.convergence_norm >= 0) {
        cfg.convergence_force_norm =
            static_cast<ConvergenceNormType>(band.convergence_norm);
    }
}

// The geometry checks shared with gpr_neb_search_local. nullptr when valid.
static const char* check_local_geometry(gpr_atoms_t atoms,
                                        const double* R_initial,
                                        const double* R_final, int n_coords,
                                        int n_images)
{
    if (n_images <= 0 || n_coords <= 0 || n_coords % 3 != 0)
        return "n_coords must be a positive multiple of 3 and n_images "
               "must be positive";
    if (atoms && !handle_is_live(live_handles().atoms, atoms))
        return "atoms handle is not live";
    if (atoms && n_coords != 3 * atoms->n_total)
        return "n_coords must equal 3 * n_atoms_total of the atoms handle";
    if (atoms && atoms->n_moving <= 0)
        return "the atoms handle has no moving atom";
    if (!all_finite(R_initial, n_coords) || !all_finite(R_final, n_coords))
        return "R_initial and R_final must be finite";
    return nullptr;
}

static gpr_neb_t run_periodic_band(
    gpr::neb::NEBOracle full_oracle, const gpr_atoms_s* atoms,
    const double* box, const double* R_initial, const double* R_final,
    int n_coords, int n_images, const gpr_periodic_band_config_t* periodic,
    const gpr_local_band_config_t* local, const std::shared_ptr<long>& calls,
    const gpr::io::TrainedGpState* seed = nullptr)
{
    const gpr_periodic_band_config_t band =
        periodic ? *periodic : gpr_periodic_band_config_defaults();
    const gpr_local_band_config_t knobs =
        local ? *local : gpr_local_band_config_defaults();
    if (const char* error = check_periodic_band(band))
        throw std::invalid_argument(error);
    if (!std::isfinite(knobs.certificate_step) || knobs.certificate_step < 0.0)
        throw std::invalid_argument(
            "certificate_step must be finite and non-negative");
    gpr::neb::GPNEBConfig neb_cfg = gpr::neb::periodicBandConfig();
    apply_periodic_band_config(band, neb_cfg);
    apply_local_band_config(knobs, neb_cfg);
    /* band.initial alone chooses the initializer, so the SIDPP request is
     * dropped unread. The certificate request goes last so that its step
     * wins over knobs.certificate_step. The local struct owns the stencil,
     * so a pending vibrational-stencil request is dropped unread. */
    apply_certificate_request(neb_cfg);
    g_neb_request = {};
    return run_configured_local_band(std::move(full_oracle), atoms, box,
                                     R_initial, R_final, n_coords, n_images,
                                     std::move(neb_cfg), calls, seed);
}

gpr_neb_t gpr_neb_search_periodic(gpr_oracle_fn oracle, void* user_data,
                                  gpr_atoms_t atoms, const double* box,
                                  const double* R_initial,
                                  const double* R_final, int n_coords,
                                  int n_images,
                                  const gpr_periodic_band_config_t* periodic,
                                  const gpr_local_band_config_t* local)
{
    GPR_TRY
    const NebRequestScope request_scope;
    if (reject_dead_atoms(__func__, atoms) != GPR_SUCCESS) return nullptr;
    if (!oracle || !R_initial || !R_final) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "gpr_neb_search_periodic needs a non-null oracle, "
                   "R_initial and R_final");
        return nullptr;
    }
    if (const char* error = check_local_geometry(atoms, R_initial, R_final,
                                                 n_coords, n_images)) {
        (void)fail(GPR_ERR_INVALID_ARG, error);
        return nullptr;
    }
    auto failed = make_oracle_flag();
    auto calls = std::make_shared<long>(0);
    auto cpp_oracle =
        make_c_neb_oracle(oracle, user_data, n_coords, failed, calls);
    return run_search(failed, [&] {
        return run_periodic_band(std::move(cpp_oracle), atoms, box, R_initial,
                                 R_final, n_coords, n_images, periodic, local,
                                 calls);
    });
    GPR_CATCH_NULL
}

}  // extern "C"

namespace gpr::capi {

gpr_neb_t searchLocalWithState(gpr_oracle_fn oracle, void* user_data,
                               gpr_atoms_t atoms, const double* box,
                               const double* R_initial, const double* R_final,
                               int n_coords, int n_images,
                               const gpr_neb_config_t* config,
                               const gpr_local_band_config_t* local,
                               const gpr::io::TrainedGpState* seed)
{
    GPR_TRY
    if (reject_dead_atoms(__func__, atoms) != GPR_SUCCESS) return nullptr;
    if (!oracle || !R_initial || !R_final) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "searchLocalWithState needs a non-null oracle, R_initial "
                   "and R_final");
        return nullptr;
    }
    if (n_images <= 0 || n_coords <= 0 || n_coords % 3 != 0) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "n_coords must be a positive multiple of 3 and n_images "
                   "must be positive");
        return nullptr;
    }
    if (atoms && n_coords != 3 * atoms->n_total) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "n_coords must equal 3 * n_atoms_total of the atoms handle");
        return nullptr;
    }
    if (atoms && atoms->n_moving <= 0) {
        (void)fail(GPR_ERR_INVALID_ARG, "the atoms handle has no moving atom");
        return nullptr;
    }
    if (!all_finite(R_initial, n_coords) || !all_finite(R_final, n_coords)) {
        (void)fail(GPR_ERR_INVALID_ARG, "R_initial and R_final must be finite");
        return nullptr;
    }
    gpr_neb_config_t neb_store;
    gpr_local_band_config_t local_store;
    const gpr_neb_config_t* neb = nullptr;
    const gpr_local_band_config_t* loc = nullptr;
    if (const char* error = resolve_local_configs(config, local, neb_store,
                                                  local_store, neb, loc)) {
        (void)fail(GPR_ERR_INVALID_ARG, error);
        return nullptr;
    }
    auto failed = make_oracle_flag();
    auto calls = std::make_shared<long>(0);
    auto cpp_oracle =
        make_c_neb_oracle(oracle, user_data, n_coords, failed, calls);
    return run_search(failed, [&] {
        return run_c_local_band(std::move(cpp_oracle), atoms, box, R_initial,
                                R_final, n_coords, n_images, neb, loc, calls,
                                seed);
    });
    GPR_CATCH_NULL
}

gpr_neb_t searchPeriodicWithState(
    gpr_oracle_fn oracle, void* user_data, gpr_atoms_t atoms, const double* box,
    const double* R_initial, const double* R_final, int n_coords, int n_images,
    const gpr_periodic_band_config_t* periodic,
    const gpr_local_band_config_t* local, const gpr::io::TrainedGpState* seed)
{
    GPR_TRY
    if (!oracle || !R_initial || !R_final) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "searchPeriodicWithState needs a non-null oracle, "
                   "R_initial and R_final");
        return nullptr;
    }
    if (const char* error = check_local_geometry(atoms, R_initial, R_final,
                                                 n_coords, n_images)) {
        (void)fail(GPR_ERR_INVALID_ARG, error);
        return nullptr;
    }
    auto failed = make_oracle_flag();
    auto calls = std::make_shared<long>(0);
    auto cpp_oracle =
        make_c_neb_oracle(oracle, user_data, n_coords, failed, calls);
    return run_search(failed, [&] {
        return run_periodic_band(std::move(cpp_oracle), atoms, box, R_initial,
                                 R_final, n_coords, n_images, periodic, local,
                                 calls, seed);
    });
    GPR_CATCH_NULL
}

}  // namespace gpr::capi

extern "C" {

gpr_neb_t gpr_neb_search_periodic_potential(
    gpr_potential_t pot, const int* atomic_nrs, const double* box,
    gpr_atoms_t atoms, const double* R_initial, const double* R_final,
    int n_coords, int n_images, const gpr_periodic_band_config_t* periodic,
    const gpr_local_band_config_t* local)
{
    GPR_TRY
    const NebRequestScope request_scope;
    if (reject_dead_atoms(__func__, atoms) != GPR_SUCCESS) return nullptr;
    if (reject_dead_potential(__func__, pot) != GPR_SUCCESS) return nullptr;
    if (!pot || !R_initial || !R_final) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "gpr_neb_search_periodic_potential needs a non-null "
                   "potential, R_initial and R_final");
        return nullptr;
    }
    if (!atoms && !atomic_nrs) {
        (void)fail(GPR_ERR_INVALID_ARG,
                   "gpr_neb_search_periodic_potential needs atomic numbers");
        return nullptr;
    }
    if (const char* error = check_local_geometry(atoms, R_initial, R_final,
                                                 n_coords, n_images)) {
        (void)fail(GPR_ERR_INVALID_ARG, error);
        return nullptr;
    }
    const int n_atoms = n_coords / 3;
    std::vector<int> z;
    if (atoms && atoms->has_atomic_nrs) {
        z.resize(static_cast<std::size_t>(atoms->n_total));
        for (int i = 0; i < atoms->n_total; ++i)
            z[static_cast<std::size_t>(i)] = atoms->config.atomicNrs(0, i);
    } else if (atomic_nrs) {
        z.assign(atomic_nrs, atomic_nrs + n_atoms);
    } else {
        z.assign(static_cast<std::size_t>(n_atoms), 1);
    }
    std::array<double, 9> box_arr{};
    if (box) std::memcpy(box_arr.data(), box, sizeof(double) * 9);
    int oracle_calls = 0;
    auto factory = [wrapper = pot->wrapper]() { return wrapper; };
    auto lazy = gpr::neb::makeLazyPotentialOracle(
        std::move(factory), std::move(z), box_arr, oracle_calls);
    auto calls = std::make_shared<long>(0);
    gpr::neb::NEBOracle cpp_oracle = [lazy,
                                      calls](const Eigen::VectorXd& positions) {
        ++*calls;
        return lazy(positions);
    };
    return run_search(pot->failed, [&] {
        return run_periodic_band(std::move(cpp_oracle), atoms, box, R_initial,
                                 R_final, n_coords, n_images, periodic, local,
                                 calls);
    });
    GPR_CATCH_NULL
}

// GP settings of the GP-accelerated NEB: those of the gprn NEB driver (the
// canonical dimer block, then the NEB GP block of makeGpSetup), with the
// caller's model config replacing the shared fields when given.
static gpr::InputParameters make_neb_gp_parameters(
    const gpr_model_config_t* model, const gpr_neb_config_t* config,
    double actdist_fro)
{
    gpr::InputParameters params;
    gpr::CanonicalDimerDefaultOptions defaults;
    defaults.report_level = model ? model->report_level : 0;
    if (actdist_fro > 0.0) defaults.actdist_fro = actdist_fro;
    gpr::applyCanonicalReadconDimerDefaults(params, defaults);

    params.gp_sigma2.value = 1e-4;
    params.jitter_sigma2.value = 1e-4;
    params.sigma2.value = 1e-4;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.prior_mu.value = 0;
    params.prior_nu.value = 20;
    params.prior_s2.value = 1;
    params.optimization_alg.value = "SCG_opt";
    params.max_iter.value = 400;
    params.tolerance_func.value = 1e-3;
    params.tolerance_sol.value = 1e-3;
    params.lambda_limit.value = 1e16;
    params.lambda.value = 100.0;
    params.curvature_mode.value = "exact";
    params.check_derivative.value = "false";
    params.scalapack_block_size.value = config->scalapack_block_size;
    params.scalapack_nprow.value = config->scalapack_nprow;

    if (model) {
        params.gp_sigma2.value = model->sigma2;
        params.sigma2.value = model->sigma2;
        params.jitter_sigma2.value = model->jitter_sigma2;
        params.magnSigma2.value = model->magn_sigma2;
        params.constSigma2.value = model->const_sigma2;
        params.prior_mu.value = model->prior_mu;
        params.prior_nu.value = model->prior_nu;
        params.prior_s2.value = model->prior_s2;
        params.max_iter.value = model->max_iter;
        params.tolerance_func.value = model->tol_func;
        params.tolerance_sol.value = model->tol_sol;
        params.report_level.value = model->report_level;
    }
    return params;
}

static gpr::neb::OCINEBConfig make_ocineb_config(const gpr_ocineb_config_t& c)
{
    gpr::neb::OCINEBConfig oci;
    oci.use_mmf = c.use_mmf != 0;
    oci.trigger_force = c.trigger_force;
    oci.trigger_factor = c.trigger_factor;
    oci.max_steps = c.max_steps;
    oci.alignment_cos_tol = c.alignment_cos_tol;
    oci.force_tolerance = c.force_tolerance;
    oci.dimer_max_phases = c.dimer_max_phases;
    oci.dimer_max_inner_iter = c.dimer_max_inner_iter;
    oci.dimer_max_rot_iter = c.dimer_max_rot_iter;
    oci.dimer_eval_image1 = c.dimer_eval_image1 != 0;
    oci.perturb_along_tangent = c.perturb_along_tangent;
    oci.max_burst_displacement = c.max_burst_displacement;
    return oci;
}

// Shared body of the GP-accelerated NEB entry points. full_oracle takes
// and returns 3 * n_atoms_total coordinates; the band moves the moving
// atoms only. A non-null oci selects OCINEB.
static gpr_neb_t run_c_gp_neb(gpr::neb::NEBOracle full_oracle,
                              const gpr_atoms_s& atoms,
                              const gpr_model_config_t* model,
                              const double* R_initial, const double* R_final,
                              int n_images, const gpr_neb_config_t* config,
                              const std::array<double, 9>& box,
                              const gpr_ocineb_config_t* oci,
                              const std::shared_ptr<long>& calls)
{
    const int n_total = atoms.n_total;
    const Eigen::Index full_coord_count =
        3 * static_cast<Eigen::Index>(n_total);
    const Eigen::VectorXd full_initial =
        Eigen::Map<const Eigen::VectorXd>(R_initial, full_coord_count);
    const Eigen::VectorXd full_final =
        Eigen::Map<const Eigen::VectorXd>(R_final, full_coord_count);

    BandLayout layout;
    std::vector<int> moving_numbers;
    std::vector<int> frozen_numbers;
    Eigen::VectorXd frozen_positions(3 * (n_total - atoms.n_moving));
    for (int i = 0, k = 0; i < n_total; ++i) {
        const int z = atoms.config.atomicNrs(0, i);
        if (atoms.config.is_frozen(0, i) == FROZEN_ATOM) {
            frozen_positions.segment<3>(3 * k++) =
                full_initial.segment<3>(3 * i);
            frozen_numbers.push_back(z);
        } else {
            layout.moving_index.push_back(i);
            moving_numbers.push_back(z);
        }
    }
    if (atoms.n_moving == n_total) layout.moving_index.clear();
    layout.full_template = full_initial;

    gpr::neb::GPNEBConfig neb_cfg;
    apply_c_neb_config(config, neb_cfg);
    neb_cfg.n_atoms = atoms.n_moving;
    neb_cfg.moving_atoms.assign(static_cast<std::size_t>(atoms.n_moving), 1);
    neb_cfg.cell = gpr::geometry::micLattice(box.data());
    // Atomic numbers key the contact floor; without them the band keeps
    // the endpoint bound.
    if (atoms.has_atomic_nrs) {
        neb_cfg.atomic_numbers = moving_numbers;
        if (layout.packed()) {
            neb_cfg.frozen_positions = frozen_positions;
            neb_cfg.frozen_atomic_numbers = frozen_numbers;
        }
    }
    if (model) {
        neb_cfg.use_zbl_prior_mean =
            neb_cfg.use_zbl_prior_mean || model->use_zbl_prior_mean != 0;
        neb_cfg.use_ff_prior_mean =
            neb_cfg.use_ff_prior_mean || model->use_ff_prior_mean != 0;
        // DEFAULT leaves GPNEBConfig::use_hssvd_solver, which is on.
        if (model->use_hssvd_backend == GPR_HSSVD_BACKEND_HSSVD)
            neb_cfg.use_hssvd_solver = true;
        else if (model->use_hssvd_backend == GPR_HSSVD_BACKEND_CHOLESKY)
            neb_cfg.use_hssvd_solver = false;
    }

    // The kernel's atoms, the frozen ones at their R_initial positions.
    gpr_atoms_s reference = atoms;
    reference.config.positions.resize(0, 0);
    gpr::AtomsConfiguration gp_atoms =
        search_atoms_config(reference, full_initial.data());
    gpr::geometry::copyMicLattice(gp_atoms.cell, box.data());
    const gpr::InputParameters gp_params =
        make_neb_gp_parameters(model, config, atoms.actdist_fro);
    neb_cfg.gp_setup = [gp_params, gp_atoms](gpr::InputParameters& params,
                                             gpr::AtomsConfiguration& cfg) {
        params = gp_params;
        cfg = gp_atoms;
    };

    // The band evaluates its moving-atom coordinates; the OCINEB dimer
    // places the frozen atoms itself and evaluates full configurations.
    gpr::neb::NEBOracle band_oracle = full_oracle;
    if (layout.packed()) {
        const Eigen::Index full_size = 3 * static_cast<Eigen::Index>(n_total);
        band_oracle = [full_oracle, layout,
                       full_size](const Eigen::VectorXd& positions)
            -> std::pair<double, Eigen::VectorXd> {
            if (positions.size() == full_size) return full_oracle(positions);
            if (positions.size() !=
                3 * static_cast<Eigen::Index>(layout.moving_index.size()))
                throw std::invalid_argument(
                    "GP NEB oracle: coordinates of neither the band nor "
                    "the full configuration");
            const auto evaluated = full_oracle(layout.unpack(positions));
            return {evaluated.first, layout.pack(evaluated.second)};
        };
    }
    const Eigen::VectorXd initial = layout.pack(full_initial);
    const Eigen::VectorXd final_state = layout.pack(full_final);

    const htst::SearchRequest request = htst::takeSearchRequest();
    htst::lastSearchHalves() = {};
    htst::validateSearchRequest(request, gp_atoms, initial.size());
    BandPrefactor prefactor(request, band_oracle, initial.size(), layout);

    auto result = std::make_unique<gpr_neb_s>();
    result->gp_used = true;
    gpr::neb::PosteriorFactorizationCounts solver_counts;
    {
        gpr::neb::PosteriorFactorizationScope counting(solver_counts);
        if (oci) {
            gpr::neb::ActiveLearningSession session;
            session.gp_setup = neb_cfg.gp_setup;
            if (!neb_cfg.restart_state_path.empty()) {
                const auto state =
                    gpr::io::loadTrainedGpState(gpr::io::resolveGpStatePath(
                        neb_cfg.restart_state_path, true));
                gpr::io::seedSession(session, state, true, initial.size());
            }
            auto oci_result = gpr::neb::runOCINEBRefined(
                std::move(band_oracle), initial, final_state, n_images, neb_cfg,
                make_ocineb_config(*oci), session);
            result->result = std::move(oci_result.neb_result);
            result->dimer_ran = oci_result.dimer_ran;
            result->dimer_converged = oci_result.dimer_converged;
            result->dimer_oracle_calls = oci_result.dimer_oracle_calls;
            result->mmf_bursts = oci_result.mmf_bursts;
            // Dimer bursts after the band still factorize this GP.
            solver_counts.hssvd =
                std::max(solver_counts.hssvd,
                         session.gp.hssvdFullFactorizationsForTesting());
            solver_counts.cholesky =
                std::max(solver_counts.cholesky,
                         session.gp.fullCholeskyFactorizationsForTesting());
        } else {
            gpr::neb::ActiveLearningSession session;
            gpr::neb::ActiveLearningSession* session_ptr = nullptr;
            if (!neb_cfg.restart_state_path.empty()) {
                const auto state =
                    gpr::io::loadTrainedGpState(gpr::io::resolveGpStatePath(
                        neb_cfg.restart_state_path, true));
                gpr::io::seedSession(session, state, true, initial.size());
                session_ptr = &session;
            }
            result->result =
                gpr::neb::gpNEB(std::move(band_oracle), initial, final_state,
                                n_images, neb_cfg, session_ptr);
        }
    }
    result->hssvd_factorizations = static_cast<long>(solver_counts.hssvd);
    result->cholesky_factorizations = static_cast<long>(solver_counts.cholesky);
    result->layout = std::move(layout);
    if (request.enabled)
        prefactor.store(*result, initial, final_state, gp_params, gp_atoms);
    return publish_band(std::move(result), *calls);
}

// The arguments the GP entry points share: nullptr when they are valid,
// the reason otherwise.
static const char* check_gp_neb_args(gpr_atoms_t atoms,
                                     const gpr_model_config_t* model,
                                     const double* R_initial,
                                     const double* R_final, int n_coords,
                                     int n_images,
                                     const gpr_neb_config_t* config)
{
    constexpr std::size_t kCoordWidth = 3;
    if (!atoms || !R_initial || !R_final || !config)
        return "GP NEB needs non-null atoms, R_initial, R_final and config";
    if (!handle_is_live(live_handles().atoms, atoms))
        return "atoms handle is not live";
    if (atoms->n_total <= 0) return "atoms handle has no atoms";
    const std::size_t total_atoms = static_cast<std::size_t>(atoms->n_total);
    if (total_atoms > std::numeric_limits<std::size_t>::max() / kCoordWidth)
        return "atom count overflows coordinate count";
    const std::size_t expected_coords = total_atoms * kCoordWidth;
    if (expected_coords >
        static_cast<std::size_t>(std::numeric_limits<int>::max()))
        return "atom count does not fit in int coordinate count";
    if (n_coords < 0 || static_cast<std::size_t>(n_coords) != expected_coords)
        return "n_coords must equal 3 * n_atoms_total of the atoms handle";
    if (n_images <= 0) return "n_images must be positive";
    if (atoms->n_moving <= 0) return "the atoms handle has no moving atom";
    if (!is_gp_neb_mode(config->mode))
        return "GP NEB needs mode GPR_NEB_GP_OIE or GPR_NEB_GP_AIE";
    if (model && model->optim_alg != GPR_OPT_SCG)
        return "the NEB GP optimizes its hyperparameters with GPR_OPT_SCG";
    if (model && model->use_hssvd_backend != GPR_HSSVD_BACKEND_DEFAULT &&
        model->use_hssvd_backend != GPR_HSSVD_BACKEND_HSSVD &&
        model->use_hssvd_backend != GPR_HSSVD_BACKEND_CHOLESKY)
        return "use_hssvd_backend must be GPR_HSSVD_BACKEND_DEFAULT, "
               "GPR_HSSVD_BACKEND_HSSVD or GPR_HSSVD_BACKEND_CHOLESKY";
    if (!all_finite(R_initial, n_coords) || !all_finite(R_final, n_coords))
        return "R_initial and R_final must be finite";
    return nullptr;
}

static gpr_neb_t gp_neb_from_oracle(
    gpr_oracle_fn oracle, void* user_data, gpr_atoms_t atoms,
    const gpr_model_config_t* model, const double* R_initial,
    const double* R_final, int n_coords, int n_images,
    const gpr_neb_config_t* config, const gpr_ocineb_config_t* oci)
{
    if (reject_dead_atoms(__func__, atoms) != GPR_SUCCESS) return nullptr;
    if (!oracle) {
        (void)fail(GPR_ERR_INVALID_ARG, "GP NEB needs a non-null oracle");
        return nullptr;
    }
    if (const char* error = check_gp_neb_args(atoms, model, R_initial, R_final,
                                              n_coords, n_images, config)) {
        (void)fail(GPR_ERR_INVALID_ARG, error);
        return nullptr;
    }
    auto failed = make_oracle_flag();
    auto calls = std::make_shared<long>(0);
    auto cpp_oracle =
        make_c_neb_oracle(oracle, user_data, n_coords, failed, calls);
    const std::array<double, 9> no_box{};
    return run_search(failed, [&] {
        return run_c_gp_neb(std::move(cpp_oracle), *atoms, model, R_initial,
                            R_final, n_images, config, no_box, oci, calls);
    });
}

gpr_neb_t gpr_neb_search_gp(gpr_oracle_fn oracle, void* user_data,
                            gpr_atoms_t atoms, const gpr_model_config_t* model,
                            const double* R_initial, const double* R_final,
                            int n_coords, int n_images,
                            const gpr_neb_config_t* config)
{
    GPR_TRY
    const NebRequestScope request_scope;
    return gp_neb_from_oracle(oracle, user_data, atoms, model, R_initial,
                              R_final, n_coords, n_images, config, nullptr);
    GPR_CATCH_NULL
}

gpr_neb_t gpr_ocineb_search(gpr_oracle_fn oracle, void* user_data,
                            gpr_atoms_t atoms, const gpr_model_config_t* model,
                            const double* R_initial, const double* R_final,
                            int n_coords, int n_images,
                            const gpr_neb_config_t* config,
                            const gpr_ocineb_config_t* oci)
{
    GPR_TRY
    const NebRequestScope request_scope;
    const gpr_ocineb_config_t defaults = gpr_ocineb_config_defaults();
    return gp_neb_from_oracle(oracle, user_data, atoms, model, R_initial,
                              R_final, n_coords, n_images, config,
                              oci ? oci : &defaults);
    GPR_CATCH_NULL
}

gpr_neb_t gpr_neb_search_gp_potential(gpr_potential_t pot, gpr_atoms_t atoms,
                                      const double* box,
                                      const gpr_model_config_t* model,
                                      const double* R_initial,
                                      const double* R_final, int n_coords,
                                      int n_images,
                                      const gpr_neb_config_t* config)
{
    GPR_TRY
    const NebRequestScope request_scope;
    if (reject_dead_atoms(__func__, atoms) != GPR_SUCCESS) return nullptr;
    if (reject_dead_potential(__func__, pot) != GPR_SUCCESS) return nullptr;
    if (!pot) {
        (void)fail(GPR_ERR_INVALID_ARG, "GP NEB needs a non-null potential");
        return nullptr;
    }
    if (const char* error = check_gp_neb_args(atoms, model, R_initial, R_final,
                                              n_coords, n_images, config)) {
        (void)fail(GPR_ERR_INVALID_ARG, error);
        return nullptr;
    }
    std::vector<int> z(static_cast<std::size_t>(atoms->n_total));
    for (int i = 0; i < atoms->n_total; ++i)
        z[static_cast<std::size_t>(i)] = atoms->config.atomicNrs(0, i);
    std::array<double, 9> box_arr{};
    if (box) std::memcpy(box_arr.data(), box, sizeof(double) * 9);
    // The lazy oracle keeps a reference to its counter.
    auto lazy_calls = std::make_shared<int>(0);
    auto factory = [wrapper = pot->wrapper]() { return wrapper; };
    auto lazy = gpr::neb::makeLazyPotentialOracle(
        std::move(factory), std::move(z), box_arr, *lazy_calls);
    auto calls = std::make_shared<long>(0);
    gpr::neb::NEBOracle cpp_oracle = [lazy, lazy_calls,
                                      calls](const Eigen::VectorXd& positions) {
        ++*calls;
        return lazy(positions);
    };
    return run_search(pot->failed, [&] {
        return run_c_gp_neb(std::move(cpp_oracle), *atoms, model, R_initial,
                            R_final, n_images, config, box_arr, nullptr, calls);
    });
    GPR_CATCH_NULL
}

int gpr_neb_result_report(gpr_neb_t result, gpr_neb_report_t* report)
{
    GPR_TRY
    if (const int live = guard_neb(__func__, result)) return live;
    if (!report || report->struct_size < offsetof(gpr_neb_report_t, gp_used))
        return fail(GPR_ERR_INVALID_ARG,
                    "report must be set with struct_size = "
                    "sizeof(gpr_neb_report_t)");
    const auto& r = result->result;
    gpr_neb_report_t local{};
    local.struct_size = report->struct_size;
    local.converged = r.converged ? 1 : 0;
    local.convergence_status = gpr_neb_result_convergence_status(result);
    local.gp_used = result->gp_used ? 1 : 0;
    local.max_energy_image = r.max_energy_image;
    local.oracle_calls = r.oracle_calls;
    local.oracle_calls_to_convergence = r.oracle_calls_to_convergence();
    local.callback_calls = result->callback_calls;
    local.outer_iterations = r.outer_iterations;
    local.hyperparameter_refits = r.hyperparameter_refits;
    local.barrier = r.barrier_energy;
    local.reverse_barrier = r.reverse_barrier_energy;
    local.dimer_ran = result->dimer_ran ? 1 : 0;
    local.dimer_converged = result->dimer_converged ? 1 : 0;
    local.dimer_oracle_calls = result->dimer_oracle_calls;
    local.mmf_bursts = result->mmf_bursts;
    local.certified = r.force_stop_certified ? 1 : 0;
    local.index = r.index_negative;
    local.n_certificate_calls = r.force_stop_certificate_calls;
    local.prior_observations = r.prior_observations;
    std::memcpy(report, &local, std::min(report->struct_size, sizeof(local)));
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_neb_result_converged(gpr_neb_t result)
{
    if (!usable_or_null(__func__, "neb", live_handles().neb, result)) return 0;
    return result->result.converged ? 1 : 0;
}

int gpr_neb_result_convergence_status(gpr_neb_t result)
{
    if (!usable_or_null(__func__, "neb", live_handles().neb, result))
        return GPR_NEB_NOT_CONVERGED;
    switch (result->result.convergence_status) {
        case gpr::neb::GPNEBConvergenceStatus::ForceTolerance:
            return GPR_NEB_FORCE_TOLERANCE;
        case gpr::neb::GPNEBConvergenceStatus::ModelNoiseFloor:
            return GPR_NEB_MODEL_NOISE_FLOOR;
        case gpr::neb::GPNEBConvergenceStatus::NotConverged:
            break;
    }
    return GPR_NEB_NOT_CONVERGED;
}

int gpr_neb_result_oracle_calls(gpr_neb_t result)
{
    if (!usable_or_null(__func__, "neb", live_handles().neb, result)) return 0;
    return result->result.oracle_calls;
}

int gpr_neb_result_outer_iterations(gpr_neb_t result)
{
    if (!usable_or_null(__func__, "neb", live_handles().neb, result)) return 0;
    return result->result.outer_iterations;
}

double gpr_neb_result_barrier(gpr_neb_t result)
{
    if (!usable_or_null(__func__, "neb", live_handles().neb, result))
        return 0.0;
    return result->result.barrier_energy;
}

int gpr_neb_result_max_energy_image(gpr_neb_t result)
{
    if (!usable_or_null(__func__, "neb", live_handles().neb, result)) return 0;
    return result->result.max_energy_image;
}

int gpr_neb_result_n_images(gpr_neb_t result)
{
    if (!usable_or_null(__func__, "neb", live_handles().neb, result) ||
        !result->result.path)
        return 0;
    return result->result.path->numImages();
}

int gpr_neb_result_image_positions(gpr_neb_t result, int image_idx, double* out,
                                   int n_coords)
{
    GPR_TRY
    if (const int live = guard_neb(__func__, result)) return live;
    if (!result->result.path) return GPR_FAIL(GPR_ERR_NULL_HANDLE);
    if (!out || image_idx < 0 ||
        image_idx >= result->result.path->numImages()) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }

    // A band over the moving atoms returns the full layout. The count
    // has to be that length, or the buffer is a truncated geometry.
    const Eigen::VectorXd pos =
        result->layout.unpack(result->result.path->image(image_idx).positions);
    if (n_coords < 0 || static_cast<Eigen::Index>(n_coords) != pos.size()) {
        return fail(GPR_ERR_INVALID_ARG,
                    "n_coords must equal the full image length");
    }
    if (n_coords > 0)
        std::memcpy(out, pos.data(),
                    static_cast<std::size_t>(n_coords) * sizeof(double));
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_neb_result_image_energy(gpr_neb_t result, int image_idx, double* out)
{
    GPR_TRY
    if (const int live = guard_neb(__func__, result)) return live;
    if (!result->result.path) return GPR_FAIL(GPR_ERR_NULL_HANDLE);
    if (!out || image_idx < 0 ||
        image_idx >= result->result.path->numImages()) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }

    *out = result->result.path->image(image_idx).energy;
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_neb_result_all_energies(gpr_neb_t result, double* out, int n_total)
{
    GPR_TRY
    if (const int live = guard_neb(__func__, result)) return live;
    if (!result->result.path) return GPR_FAIL(GPR_ERR_NULL_HANDLE);
    if (!out) return GPR_FAIL(GPR_ERR_INVALID_ARG);

    const int n = result->result.path->numImages();
    if (n_total != n) {
        return fail(GPR_ERR_INVALID_ARG,
                    "n_total must equal the number of images");
    }
    for (int i = 0; i < n; ++i)
        out[i] = result->result.path->image(i).energy;
    return GPR_SUCCESS;
    GPR_CATCH
}

void gpr_neb_result_destroy(gpr_neb_t result)
{
    clear_non_oracle_error();
    if (!result) return;
    destroy_retired(__func__, "neb", result,
                    retire_handle(live_handles().neb, result));
}

// ======================================================================
// Section 10: Minimizer
// ======================================================================

int gpr_minimize(gpr_oracle_fn oracle, void* user_data, const double* R_init,
                 int n_coords, gpr_atoms_t atoms,
                 const gpr_minimize_config_t* config, double* R_final,
                 double* E_final, double* G_final, int* converged,
                 int* n_oracle_calls)
{
    GPR_TRY
    const MinimizeRequestScope request_scope;
    if (const int dead = reject_dead_atoms(__func__, atoms)) return dead;
    if (!oracle || !R_init || !atoms || !config || !R_final || !E_final)
        return fail(GPR_ERR_INVALID_ARG,
                    "gpr_minimize needs non-null oracle, R_init, atoms, "
                    "config, R_final and E_final");
    if (n_coords <= 0)
        return fail(GPR_ERR_INVALID_ARG, "n_coords must be positive");

    // Map C oracle. The minimizer has no rejected-trial path, so the first
    // failed evaluation ends the run with GPR_ERR_ORACLE.
    auto failed = make_oracle_flag();
    gpr::optim::OracleFn cpp_oracle =
        [oracle, user_data, n_coords, failed](
            const Eigen::VectorXd& pos) -> std::pair<double, Eigen::VectorXd> {
        double e = 0.0;
        Eigen::VectorXd g(n_coords);
        oracle(n_coords, pos.data(), &e, g.data(), user_data);
        if (!std::isfinite(e) || !g.allFinite())
            throw_oracle_failure(failed, "non-finite energy or gradient");
        return {e, g};
    };

    // Map config
    gpr::optim::MinimizationConfig min_cfg;
    min_cfg.trust_radius = config->trust_radius;
    min_cfg.conv_tol = config->conv_tol;
    min_cfg.max_iter = config->max_iter;
    min_cfg.max_oracle_calls = config->max_oracle_calls;
    min_cfg.gp_train_iter = config->gp_train_iter;
    min_cfg.n_initial_perturb = config->n_initial_perturb;
    min_cfg.perturb_scale = config->perturb_scale;
    min_cfg.max_move = config->max_move;
    min_cfg.max_training_points = config->max_training_points;
    min_cfg.fps_history = config->fps_history;
    min_cfg.jitter_sigma2 = config->jitter_sigma2;
    min_cfg.verbose = (config->verbose != 0);
    min_cfg.seed = config->seed;
    if (request_scope.max_inner_steps() >= 1) {
        min_cfg.max_inner_steps = request_scope.max_inner_steps();
    }

    Eigen::VectorXd x_init =
        Eigen::Map<const Eigen::VectorXd>(R_init, n_coords);

    const htst::SearchRequest request = htst::takeSearchRequest();
    htst::lastSearchHalves() = {};
    htst::validateSearchRequest(request, atoms->config, n_coords);
    htst::EvaluationRecord record;
    gpr::optim::OracleFn search_oracle = cpp_oracle;
    if (request.enabled)
        search_oracle = [&record, cpp_oracle](const Eigen::VectorXd& pos) {
            auto evaluated = cpp_oracle(pos);
            record.add(pos, evaluated.first, evaluated.second);
            return evaluated;
        };

    auto result = run_search(failed, [&] {
        return gpr::optim::gp_minimize(search_oracle, x_init, atoms->config,
                                       min_cfg);
    });
    if (request.enabled) {
        const auto gradient = [cpp_oracle](const Eigen::VectorXd& x) {
            return cpp_oracle(x).second;
        };
        htst::lastSearchHalves()[GPR_HTST_REACTANT] = htst::minimumHalf(
            record, result.x_final, atoms->config, gradient, request);
    }

    std::memcpy(R_final, result.x_final.data(), n_coords * sizeof(double));
    *E_final = result.e_final;
    if (G_final) {
        std::memcpy(G_final, result.g_final.data(), n_coords * sizeof(double));
    }
    if (converged) *converged = result.converged ? 1 : 0;
    if (n_oracle_calls) *n_oracle_calls = result.oracle_calls;

    return GPR_SUCCESS;
    GPR_CATCH
}

struct NamedPotentialCall {
    gpr_potential_t pot;
    const int* atomic_nrs;
    const double* box;
};

// C linkage matches gpr_oracle_fn. The function stays internal: it is not
// part of the exported interface. An engine error is rethrown after the
// oracle-failure mark so the minimizer reports GPR_ERR_ORACLE and the
// engine's own message.
extern "C" {
static void gpr_named_potential_oracle(int n_coords, const double* positions,
                                       double* energy, double* gradient,
                                       void* user_data)
{
    const auto* call = static_cast<const NamedPotentialCall*>(user_data);
    try {
        std::vector<double> force(static_cast<std::size_t>(n_coords));
        call->pot->wrapper.force(n_coords / 3, positions, call->atomic_nrs,
                                 force.data(), energy, nullptr, call->box);
        for (int i = 0; i < n_coords; ++i)
            gradient[i] = -force[static_cast<std::size_t>(i)];
    } catch (const std::exception& error) {
        g_oracle_failed = true;
        throw std::runtime_error(error.what());
    }
}
}

int gpr_minimize_potential(gpr_potential_t pot, const int* atomic_nrs,
                           const double* box, const double* R_init,
                           int n_coords, gpr_atoms_t atoms,
                           const gpr_minimize_config_t* config, double* R_final,
                           double* E_final, double* G_final, int* converged,
                           int* n_oracle_calls)
{
    if (const int dead = reject_dead_potential(__func__, pot)) return dead;
    if (!pot || !atomic_nrs || !box || n_coords <= 0 || n_coords % 3 != 0)
        return fail(GPR_ERR_INVALID_ARG,
                    "gpr_minimize_potential needs a potential, atomic numbers, "
                    "a box and a positive multiple of 3 coordinates");
    if (!all_finite(box, 9))
        return fail(GPR_ERR_INVALID_ARG, "box must be finite");
    NamedPotentialCall call{pot, atomic_nrs, box};
    return gpr_minimize(gpr_named_potential_oracle, &call, R_init, n_coords,
                        atoms, config, R_final, E_final, G_final, converged,
                        n_oracle_calls);
}

// ======================================================================
// Section 11: Analytical Potentials
// ======================================================================

int gpr_potential_lj(const double* x, int n_atoms, double epsilon, double sigma,
                     double* E_out, double* G_out)
{
    GPR_TRY
    if (!x || !E_out || !G_out || n_atoms <= 0)
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (n_atoms > std::numeric_limits<int>::max() / 3) {
        return fail(GPR_ERR_SIZE_LIMIT,
                    "3 * n_atoms does not fit in the coordinate index");
    }

    std::vector<double> xv(x, x + 3 * n_atoms);
    auto [e, g] = gpr::potentials::lj_energy_gradient(xv, epsilon, sigma);
    *E_out = e;
    std::memcpy(G_out, g.data(), 3 * n_atoms * sizeof(double));
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_potential_muller_brown(const double* xy, double* E_out, double* G_out)
{
    GPR_TRY
    if (!xy || !E_out || !G_out) return GPR_FAIL(GPR_ERR_INVALID_ARG);

    std::vector<double> xyv(xy, xy + 2);
    auto [e, g] = gpr::potentials::muller_brown_energy_gradient(xyv);
    *E_out = e;
    G_out[0] = g[0];
    G_out[1] = g[1];
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_potential_leps(const double* r, double* E_out, double* G_out)
{
    GPR_TRY
    if (!r || !E_out || !G_out) return GPR_FAIL(GPR_ERR_INVALID_ARG);

    std::vector<double> rv(r, r + 2);
    auto [e, g] = gpr::potentials::leps_energy_gradient(rv);
    *E_out = e;
    G_out[0] = g[0];
    G_out[1] = g[1];
    return GPR_SUCCESS;
    GPR_CATCH
}

// Oracle adapters

// A callback reports failure with a non-finite energy. A null argument is
// that failure, not a process abort.
static void oracle_failed(double* energy)
{
    if (energy) *energy = std::numeric_limits<double>::quiet_NaN();
}

static bool oracle_coords_mismatch(int n_coords, int expected,
                                   const char* oracle_name, double* energy)
{
    if (n_coords == expected) return false;
    const std::string message = std::string(oracle_name) + ": expected " +
                                std::to_string(expected) +
                                " coordinates, got " + std::to_string(n_coords);
    (void)fail(GPR_ERR_INVALID_ARG, message.c_str());
    oracle_failed(energy);
    return true;
}

void gpr_oracle_lj(int n_coords, const double* positions, double* energy,
                   double* gradient, void* user_data)
{
    auto* params = static_cast<gpr_lj_params_t*>(user_data);
    if (!params || params->n_atoms <= 0 || !positions || !energy || !gradient) {
        oracle_failed(energy);
        return;
    }
    if (params->n_atoms > std::numeric_limits<int>::max() / 3) {
        (void)fail(GPR_ERR_SIZE_LIMIT,
                   "gpr_oracle_lj: 3 * n_atoms does not fit in the "
                   "coordinate index");
        oracle_failed(energy);
        return;
    }
    if (oracle_coords_mismatch(n_coords, 3 * params->n_atoms, "gpr_oracle_lj",
                               energy))
        return;
    if (gpr_potential_lj(positions, params->n_atoms, params->epsilon,
                         params->sigma, energy, gradient) != GPR_SUCCESS)
        oracle_failed(energy);
}

void gpr_oracle_muller_brown(int n_coords, const double* positions,
                             double* energy, double* gradient,
                             void* /*user_data*/)
{
    if (!positions || !energy || !gradient) {
        oracle_failed(energy);
        return;
    }
    if (oracle_coords_mismatch(n_coords, 2, "gpr_oracle_muller_brown", energy))
        return;
    if (gpr_potential_muller_brown(positions, energy, gradient) != GPR_SUCCESS)
        oracle_failed(energy);
}

void gpr_oracle_leps(int n_coords, const double* positions, double* energy,
                     double* gradient, void* /*user_data*/)
{
    if (!positions || !energy || !gradient) {
        oracle_failed(energy);
        return;
    }
    if (oracle_coords_mismatch(n_coords, 2, "gpr_oracle_leps", energy)) return;
    if (gpr_potential_leps(positions, energy, gradient) != GPR_SUCCESS)
        oracle_failed(energy);
}

// ======================================================================
// Section 12: Runtime Configuration
// ======================================================================

int gpr_last_status(void)
{
    return g_last_status;
}

int gpr_set_linalg_threads(int threads)
{
    GPR_TRY
    if (threads < 1)
        return fail(GPR_ERR_INVALID_ARG, "linalg threads must be at least 1");
    gpr::linalg::configureLinalgThreads(threads);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_set_training_product(const char* spec)
{
    GPR_TRY
    try {
        gpr::linalg::configureTrainingProductLibrary(spec ? spec : "");
    } catch (const std::invalid_argument&) {
        throw;
    } catch (const std::length_error&) {
        throw;
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception& e) {
        // A library, provider or device that cannot be loaded.
        return fail(GPR_ERR_UNSUPPORTED, e.what());
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_training_product_configured(void)
{
    return gpr::linalg::trainingProductConfigured() ? 1 : 0;
}

int gpr_check_model_package(const char* path)
{
    GPR_TRY
    if (!path || !*path)
        return fail(GPR_ERR_INVALID_ARG, "model package path is empty");
    if (!std::ifstream(path, std::ios::binary)) {
        const std::string message =
            std::string("cannot open model package ") + path;
        return fail(GPR_ERR_INVALID_ARG, message.c_str());
    }
    try {
        pot::requireAotiPackageRunsOnHost(path);
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception& e) {
        return fail(GPR_ERR_UNSUPPORTED, e.what());
    }
    return GPR_SUCCESS;
    GPR_CATCH
}
/* -- Section 6f: Scalar surrogate and parameter search (ABI 1.26) ------- */

static int guard_sgp(const char* function, gpr_sgp_t sgp)
{
    if (!sgp) return fail_in(function, GPR_ERR_NULL_HANDLE);
    if (handle_is_live(live_handles().sgp, sgp)) return GPR_SUCCESS;
    const std::string message =
        std::string(function) + ": sgp handle is not live";
    return fail(GPR_ERR_NULL_HANDLE, message.c_str());
}

static int guard_psearch(const char* function, gpr_psearch_t search)
{
    if (!search) return fail_in(function, GPR_ERR_NULL_HANDLE);
    if (handle_is_live(live_handles().psearch, search)) return GPR_SUCCESS;
    const std::string message =
        std::string(function) + ": psearch handle is not live";
    return fail(GPR_ERR_NULL_HANDLE, message.c_str());
}

// GPR_SUCCESS with the radial shape of an accepted gpr_bq_kernel_t value.
static int sgp_radial_kind(const char* function, int kernel,
                           gpr::bo::RadialKind& radial)
{
    switch (kernel) {
        case GPR_BQ_KERNEL_SE:
            radial = gpr::bo::RadialKind::SquaredExponential;
            return GPR_SUCCESS;
        case GPR_BQ_KERNEL_MATERN32_ISOTROPIC:
            radial = gpr::bo::RadialKind::Matern32;
            return GPR_SUCCESS;
        case GPR_BQ_KERNEL_MATERN52_ISOTROPIC:
            radial = gpr::bo::RadialKind::Matern52;
            return GPR_SUCCESS;
        case GPR_BQ_KERNEL_MATERN32_PRODUCT:
        case GPR_BQ_KERNEL_MATERN52_PRODUCT: {
            const std::string message =
                std::string(function) +
                ": product kernels are not supported; use the squared "
                "exponential or an isotropic Matern kernel";
            return fail(GPR_ERR_UNSUPPORTED, message.c_str());
        }
        default:
            return fail_in(function, GPR_ERR_INVALID_ARG);
    }
}

gpr_sgp_t gpr_sgp_create(int dimension, int kernel)
{
    GPR_TRY
    if (dimension <= 0) {
        (void)GPR_FAIL(GPR_ERR_INVALID_ARG);
        return nullptr;
    }
    gpr::bo::RadialKind radial = gpr::bo::RadialKind::SquaredExponential;
    if (sgp_radial_kind(__func__, kernel, radial) != GPR_SUCCESS) {
        return nullptr;
    }
    return publish_handle(live_handles().sgp,
                          std::make_unique<gpr_sgp_s>(dimension, radial));
    GPR_CATCH_NULL
}

void gpr_sgp_destroy(gpr_sgp_t sgp)
{
    clear_non_oracle_error();
    if (!sgp) return;
    destroy_retired(__func__, "sgp", sgp,
                    retire_handle(live_handles().sgp, sgp));
}

int gpr_sgp_n_observations(gpr_sgp_t sgp)
{
    if (!usable_or_null(__func__, "sgp", live_handles().sgp, sgp)) return 0;
    return static_cast<int>(sgp->y.size());
}

int gpr_sgp_set_kernel(gpr_sgp_t sgp, int kernel)
{
    GPR_TRY
    if (const int live = guard_sgp(__func__, sgp)) return live;
    gpr::bo::RadialKind radial = gpr::bo::RadialKind::SquaredExponential;
    if (const int status = sgp_radial_kind(__func__, kernel, radial)) {
        return status;
    }
    sgp->surrogate.setRadialKind(radial);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_sgp_set_mean_basis(gpr_sgp_t sgp, int basis)
{
    GPR_TRY
    if (const int live = guard_sgp(__func__, sgp)) return live;
    switch (basis) {
        case GPR_BQ_BASIS_NONE:
            sgp->surrogate.setMeanBasis(gpr::bo::MeanBasisKind::None);
            break;
        case GPR_BQ_BASIS_CONSTANT:
            sgp->surrogate.setMeanBasis(gpr::bo::MeanBasisKind::Constant);
            break;
        case GPR_BQ_BASIS_AFFINE:
            sgp->surrogate.setMeanBasis(gpr::bo::MeanBasisKind::Affine);
            break;
        default:
            return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_sgp_set_hyperparameters_checked(gpr_sgp_t sgp,
                                        const double* length_scales,
                                        size_t length_scales_len,
                                        double signal_variance,
                                        double noise_variance)
{
    GPR_TRY
    if (const int live = guard_sgp(__func__, sgp)) return live;
    const size_t dimension = static_cast<size_t>(sgp->surrogate.dimension());
    if (!length_scales ||
        (length_scales_len != 1 && length_scales_len != dimension)) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    gpr::bo::ScalarHyperparameters hyper;
    hyper.length_scales = Eigen::Map<const Eigen::VectorXd>(
        length_scales, static_cast<Eigen::Index>(length_scales_len));
    hyper.signal_variance = signal_variance;
    hyper.noise_variance = noise_variance;
    sgp->surrogate.setHyperparameters(hyper);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_sgp_get_hyperparameters_checked(gpr_sgp_t sgp,
                                        double* length_scales_out,
                                        size_t length_scales_len,
                                        double* signal_variance_out,
                                        double* noise_variance_out)
{
    GPR_TRY
    if (const int live = guard_sgp(__func__, sgp)) return live;
    const gpr::bo::ScalarHyperparameters& hyper =
        sgp->surrogate.hyperparameters();
    const Eigen::Index dimension = sgp->surrogate.dimension();
    if (!length_scales_out ||
        length_scales_len < static_cast<size_t>(dimension)) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    Eigen::Map<Eigen::VectorXd>(length_scales_out, dimension) =
        hyper.length_scales;
    if (signal_variance_out) *signal_variance_out = hyper.signal_variance;
    if (noise_variance_out) *noise_variance_out = hyper.noise_variance;
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_sgp_observe_checked(gpr_sgp_t sgp, const double* X, size_t X_len,
                            const double* y, size_t y_len,
                            const double* noise_var, size_t noise_var_len,
                            int n_obs, int n_dims)
{
    GPR_TRY
    const long long grid = extent_product(n_obs, n_dims);
    GPR_CHECK_EXTENT("X", X, X_len, grid);
    GPR_CHECK_EXTENT("y", y, y_len, n_obs > 0 ? n_obs : -1);
    if (noise_var != nullptr) {
        GPR_CHECK_EXTENT("noise_var", noise_var, noise_var_len,
                         n_obs > 0 ? n_obs : -1);
    } else if (noise_var_len != 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (const int live = guard_sgp(__func__, sgp)) return live;
    if (!X || !y || n_obs <= 0 || n_dims != sgp->surrogate.dimension() ||
        !all_finite(X, grid) || !all_finite(y, n_obs)) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    const bool row_noise = noise_var != nullptr;
    const Eigen::Index old_rows = sgp->y.size();
    if (old_rows > 0 && row_noise != sgp->row_noise) {
        return fail(GPR_ERR_INVALID_ARG,
                    "gpr_sgp_observe_checked: supply a noise variance for "
                    "every row or for none");
    }
    if (row_noise) {
        for (int i = 0; i < n_obs; ++i) {
            if (!(noise_var[i] >= 0.0) || !std::isfinite(noise_var[i])) {
                return GPR_FAIL(GPR_ERR_INVALID_ARG);
            }
        }
    }
    Eigen::MatrixXd x(old_rows + n_obs, n_dims);
    Eigen::VectorXd values(old_rows + n_obs);
    Eigen::VectorXd noise;
    if (old_rows > 0) {
        x.topRows(old_rows) = sgp->x;
        values.head(old_rows) = sgp->y;
    }
    x.bottomRows(n_obs) = bq_matrix(X, n_obs, n_dims);
    values.tail(n_obs) = Eigen::Map<const Eigen::VectorXd>(y, n_obs);
    if (row_noise) {
        noise.resize(old_rows + n_obs);
        if (old_rows > 0) noise.head(old_rows) = sgp->noise;
        noise.tail(n_obs) = Eigen::Map<const Eigen::VectorXd>(noise_var, n_obs);
    }
    sgp->surrogate.setObservations(x, values, noise);
    sgp->x = std::move(x);
    sgp->y = std::move(values);
    sgp->noise = std::move(noise);
    sgp->row_noise = row_noise;
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_sgp_fit_checked(gpr_sgp_t sgp, int optimize, int n_starts,
                        double* log_marginal_likelihood_out)
{
    GPR_TRY
    if (const int live = guard_sgp(__func__, sgp)) return live;
    if (optimize != 0 && n_starts <= 0) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    if (sgp->y.size() == 0) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    // The fit runs on a copy, so a failure leaves the handle as it was.
    gpr::bo::ScalarSurrogate trial = sgp->surrogate;
    if (optimize != 0) {
        gpr::bo::ScalarFitConfig config;
        config.starts = n_starts;
        try {
            trial.optimizeHyperparameters(config);
        } catch (const std::invalid_argument&) {
            throw;
        } catch (const std::runtime_error& error) {
            return fail(GPR_ERR_OPTIMIZER, error.what());
        }
    } else if (!trial.fit()) {
        return fail(GPR_ERR_CHOLESKY,
                    "gpr_sgp_fit_checked: the covariance of the observations "
                    "does not factor");
    }
    const double likelihood = trial.logMarginalLikelihood();
    sgp->surrogate = std::move(trial);
    if (log_marginal_likelihood_out) {
        *log_marginal_likelihood_out = likelihood;
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_sgp_predict_checked(gpr_sgp_t sgp, const double* X_queries,
                            size_t X_len, int n_queries, int n_dims,
                            double query_noise_var, double* mean_out,
                            size_t mean_len, double* std_out, size_t std_len)
{
    GPR_TRY
    const long long grid = extent_product(n_queries, n_dims);
    GPR_CHECK_EXTENT("X_queries", X_queries, X_len, grid);
    GPR_CHECK_EXTENT("mean_out", mean_out, mean_len,
                     n_queries > 0 ? n_queries : -1);
    if (std_out != nullptr) {
        GPR_CHECK_EXTENT("std_out", std_out, std_len,
                         n_queries > 0 ? n_queries : -1);
    } else if (std_len != 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (const int live = guard_sgp(__func__, sgp)) return live;
    if (!X_queries || !mean_out || n_queries <= 0 ||
        n_dims != sgp->surrogate.dimension() || !all_finite(X_queries, grid) ||
        !(query_noise_var >= 0.0) || !std::isfinite(query_noise_var)) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (!sgp->surrogate.fitted()) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    Eigen::VectorXd mean;
    Eigen::VectorXd deviation;
    sgp->surrogate.predictObservation(
        bq_matrix(X_queries, n_queries, n_dims),
        Eigen::VectorXd::Constant(1, query_noise_var), mean, deviation);
    Eigen::Map<Eigen::VectorXd>(mean_out, n_queries) = mean;
    if (std_out) Eigen::Map<Eigen::VectorXd>(std_out, n_queries) = deviation;
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_sgp_noise_reduction_checked(gpr_sgp_t sgp, const double* query,
                                    size_t query_len, const double* reductions,
                                    size_t reductions_len, double* gains_out,
                                    size_t gains_len)
{
    GPR_TRY
    if (const int live = guard_sgp(__func__, sgp)) return live;
    if (!sgp->surrogate.fitted()) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    const auto dimension = sgp->surrogate.dimension();
    const auto rows = sgp->surrogate.observationCount();
    GPR_CHECK_EXTENT("query", query, query_len, dimension);
    GPR_CHECK_EXTENT("reductions", reductions, reductions_len, rows);
    GPR_CHECK_EXTENT("gains_out", gains_out, gains_len, rows);
    if (!query || !reductions || !gains_out || !all_finite(query, dimension)) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    const auto gains = sgp->surrogate.process().varianceReductionFromNoise(
        Eigen::Map<const Eigen::VectorXd>(query, dimension),
        Eigen::Map<const Eigen::VectorXd>(reductions, rows));
    Eigen::Map<Eigen::VectorXd>(gains_out, rows) = gains;
    return GPR_SUCCESS;
    GPR_CATCH
}

gpr_psearch_t gpr_psearch_create(const double* lower, size_t lower_len,
                                 const double* upper, size_t upper_len,
                                 const int* axis_kind, size_t axis_kind_len,
                                 int dimension, int kernel, int noisy)
{
    GPR_TRY
    if (dimension <= 0 || !lower || !upper ||
        lower_len < static_cast<size_t>(dimension) ||
        upper_len < static_cast<size_t>(dimension) ||
        (axis_kind != nullptr &&
         axis_kind_len < static_cast<size_t>(dimension)) ||
        (axis_kind == nullptr && axis_kind_len != 0)) {
        (void)GPR_FAIL(GPR_ERR_INVALID_ARG);
        return nullptr;
    }
    auto result = std::make_unique<gpr_psearch_s>();
    if (sgp_radial_kind(__func__, kernel, result->config.radial) !=
        GPR_SUCCESS) {
        return nullptr;
    }
    result->config.fit_hyperparameters = true;
    result->config.noisy_objective = noisy != 0;
    for (int axis = 0; axis < dimension; ++axis) {
        gpr::bo::ParameterBound bound;
        bound.lower = lower[axis];
        bound.upper = upper[axis];
        const int kind =
            axis_kind != nullptr ? axis_kind[axis] : GPR_PSEARCH_AXIS_LINEAR;
        if (kind == GPR_PSEARCH_AXIS_LOG) {
            bound.logarithmic = true;
        } else if (kind == GPR_PSEARCH_AXIS_INTEGER) {
            bound.integer = true;
        } else if (kind != GPR_PSEARCH_AXIS_LINEAR) {
            (void)GPR_FAIL(GPR_ERR_INVALID_ARG);
            return nullptr;
        }
        gpr::bo::validateBound(bound);
        result->bounds.push_back(std::move(bound));
    }
    return publish_handle(live_handles().psearch, std::move(result));
    GPR_CATCH_NULL
}

void gpr_psearch_destroy(gpr_psearch_t search)
{
    clear_non_oracle_error();
    if (!search) return;
    destroy_retired(__func__, "psearch", search,
                    retire_handle(live_handles().psearch, search));
}

int gpr_psearch_set_allowed_values_checked(gpr_psearch_t search, int axis,
                                           const double* values,
                                           size_t values_len, int categorical)
{
    GPR_TRY
    if (const int live = guard_psearch(__func__, search)) return live;
    if (search->search) {
        return fail(GPR_ERR_INVALID_ARG,
                    "gpr_psearch_set_allowed_values_checked: the axes are "
                    "fixed after the first observation or proposal");
    }
    if (axis < 0 || axis >= static_cast<int>(search->bounds.size()) ||
        !values || values_len == 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    gpr::bo::ParameterBound bound =
        search->bounds[static_cast<std::size_t>(axis)];
    bound.allowed_values.assign(values, values + values_len);
    bound.categorical = categorical != 0;
    gpr::bo::validateBound(bound);
    search->bounds[static_cast<std::size_t>(axis)] = std::move(bound);
    return GPR_SUCCESS;
    GPR_CATCH
}

// A working copy. The handle takes it only after the call succeeds, so a
// rejected observation, proposal, or incumbent query leaves the previous
// handle in place, including one whose search object is still unset.
static std::unique_ptr<gpr::bo::ParameterSearch> psearch_trial(
    gpr_psearch_t search)
{
    if (search->search) {
        return std::make_unique<gpr::bo::ParameterSearch>(*search->search);
    }
    return std::make_unique<gpr::bo::ParameterSearch>(search->bounds,
                                                      search->config);
}

int gpr_psearch_observe_checked(gpr_psearch_t search, const double* X,
                                size_t X_len, const double* y, size_t y_len,
                                const double* noise_var, size_t noise_var_len,
                                const double* constraint, size_t constraint_len,
                                int n_obs, int n_dims)
{
    GPR_TRY
    const long long grid = extent_product(n_obs, n_dims);
    const long long rows = n_obs > 0 ? n_obs : -1;
    GPR_CHECK_EXTENT("X", X, X_len, grid);
    GPR_CHECK_EXTENT("y", y, y_len, rows);
    if (noise_var != nullptr) {
        GPR_CHECK_EXTENT("noise_var", noise_var, noise_var_len, rows);
    } else if (noise_var_len != 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (constraint != nullptr) {
        GPR_CHECK_EXTENT("constraint", constraint, constraint_len, rows);
    } else if (constraint_len != 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (const int live = guard_psearch(__func__, search)) return live;
    if (!X || !y || n_obs <= 0 ||
        n_dims != static_cast<int>(search->bounds.size())) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    // The rows go into a copy, so a rejected row leaves the handle as it
    // was. The copy is published only after every row is accepted.
    auto trial = psearch_trial(search);
    const Eigen::MatrixXd points = bq_matrix(X, n_obs, n_dims);
    for (int i = 0; i < n_obs; ++i) {
        gpr::bo::ParameterObservation observation;
        observation.parameters = points.row(i).transpose();
        observation.loss = y[i];
        if (noise_var != nullptr) {
            if (!(noise_var[i] >= 0.0)) return GPR_FAIL(GPR_ERR_INVALID_ARG);
            observation.noise_variance = noise_var[i];
        }
        if (constraint != nullptr) observation.constraint = constraint[i];
        trial->observe(observation);
    }
    search->search = std::move(trial);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_psearch_propose_checked(gpr_psearch_t search, int q, double* X_out,
                                size_t X_len, int n_dims, int* n_proposed_out)
{
    GPR_TRY
    GPR_CHECK_EXTENT("X_out", X_out, X_len, extent_product(q, n_dims));
    if (const int live = guard_psearch(__func__, search)) return live;
    if (!X_out || !n_proposed_out || q <= 0 ||
        n_dims != static_cast<int>(search->bounds.size())) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    auto trial = psearch_trial(search);
    std::vector<Eigen::VectorXd> batch;
    try {
        batch = trial->propose(q);
    } catch (const std::invalid_argument&) {
        throw;
    } catch (const std::runtime_error& error) {
        return fail(GPR_ERR_CHOLESKY, error.what());
    }
    for (std::size_t row = 0; row < batch.size(); ++row) {
        for (int dim = 0; dim < n_dims; ++dim) {
            X_out[row * static_cast<std::size_t>(n_dims) +
                  static_cast<std::size_t>(dim)] = batch[row][dim];
        }
    }
    *n_proposed_out = static_cast<int>(batch.size());
    search->search = std::move(trial);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_psearch_best_checked(gpr_psearch_t search, double* x_out, size_t x_len,
                             double* loss_out)
{
    GPR_TRY
    if (const int live = guard_psearch(__func__, search)) return live;
    const std::size_t dimension = search->bounds.size();
    if (!x_out || x_len < dimension) return GPR_FAIL(GPR_ERR_INVALID_ARG);
    auto trial = psearch_trial(search);
    gpr::bo::ParameterSearchResult best;
    try {
        best = trial->best();
    } catch (const std::invalid_argument&) {
        throw;
    } catch (const std::logic_error&) {
        return fail(GPR_ERR_NOT_TRAINED,
                    "gpr_psearch_best_checked: no feasible observation");
    } catch (const std::runtime_error& error) {
        return fail(GPR_ERR_CHOLESKY, error.what());
    }
    for (std::size_t dim = 0; dim < dimension; ++dim) {
        x_out[dim] = best.parameters[static_cast<Eigen::Index>(dim)];
    }
    if (loss_out) *loss_out = best.loss;
    search->search = std::move(trial);
    return GPR_SUCCESS;
    GPR_CATCH
}

/* -- Section 6g: Molecular surrogate trained on Hessians (ABI 1.30) ----- */

static int guard_hgp(const char* function, gpr_hgp_t hgp)
{
    if (!hgp) return fail_in(function, GPR_ERR_NULL_HANDLE);
    if (handle_is_live(live_handles().hgp, hgp)) return GPR_SUCCESS;
    const std::string message =
        std::string(function) + ": hgp handle is not live";
    return fail(GPR_ERR_NULL_HANDLE, message.c_str());
}

gpr_hgp_t gpr_hgp_create(const int* atom_types, size_t atom_types_len)
{
    GPR_TRY
    // A Hessian has 9 n^2 elements, and extents are int.
    if (!atom_types || atom_types_len < 2 || atom_types_len > 10000) {
        (void)GPR_FAIL(GPR_ERR_INVALID_ARG);
        return nullptr;
    }
    return publish_handle(live_handles().hgp,
                          std::make_unique<gpr_hgp_s>(std::vector<int>(
                              atom_types, atom_types + atom_types_len)));
    GPR_CATCH_NULL
}

void gpr_hgp_destroy(gpr_hgp_t hgp)
{
    clear_non_oracle_error();
    if (!hgp) return;
    destroy_retired(__func__, "hgp", hgp,
                    retire_handle(live_handles().hgp, hgp));
}

int gpr_hgp_n_observations(gpr_hgp_t hgp)
{
    if (!usable_or_null(__func__, "hgp", live_handles().hgp, hgp)) return 0;
    return hgp->model.observationCount();
}

int gpr_hgp_get_hyperparameters_checked(gpr_hgp_t hgp,
                                        double* length_scales_out,
                                        size_t length_scales_len,
                                        int* n_length_scales_out,
                                        double* signal_variance_out)
{
    GPR_TRY
    if (const int live = guard_hgp(__func__, hgp)) return live;
    const Eigen::VectorXd& scales = hgp->model.lengthScales();
    if (length_scales_out != nullptr) {
        GPR_CHECK_EXTENT("length_scales_out", length_scales_out,
                         length_scales_len, scales.size());
        Eigen::Map<Eigen::VectorXd>(length_scales_out, scales.size()) = scales;
    } else if (length_scales_len != 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (n_length_scales_out) {
        *n_length_scales_out = static_cast<int>(scales.size());
    }
    if (signal_variance_out) {
        *signal_variance_out = hgp->model.signalVariance();
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_hgp_observe_checked(gpr_hgp_t hgp, const double* X, size_t X_len,
                            const double* E, size_t E_len, const double* G,
                            size_t G_len, const double* H, size_t H_len,
                            int n_obs, int n_coords, double noise_energy,
                            double noise_gradient, double noise_hessian)
{
    GPR_TRY
    if (const int live = guard_hgp(__func__, hgp)) return live;
    if (!X || !E || !G || n_obs <= 0 ||
        n_coords != 3 * hgp->model.atomCount()) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    const long long grid = extent_product(n_obs, n_coords);
    const long long square = static_cast<long long>(n_coords) * n_coords;
    GPR_CHECK_EXTENT("X", X, X_len, grid);
    GPR_CHECK_EXTENT("E", E, E_len, n_obs);
    GPR_CHECK_EXTENT("G", G, G_len, grid);
    if (H != nullptr) {
        GPR_CHECK_EXTENT("H", H, H_len, n_obs * square);
    } else if (H_len != 0) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    const gpr::HessianSurrogateNoise noise{noise_energy, noise_gradient,
                                           noise_hessian};
    const auto append = [&](gpr::HessianSurrogate& model) {
        for (Eigen::Index i = 0; i < n_obs; ++i) {
            const Eigen::VectorXd x =
                Eigen::Map<const Eigen::VectorXd>(X + i * n_coords, n_coords);
            const Eigen::VectorXd g =
                Eigen::Map<const Eigen::VectorXd>(G + i * n_coords, n_coords);
            Eigen::MatrixXd h;
            if (H) {
                h = Eigen::Map<const Eigen::MatrixXd>(H + i * square, n_coords,
                                                      n_coords);
            }
            model.observe(x, E[i], g, H ? &h : nullptr, noise);
        }
    };
    // A rejected geometry throws here, before the handle has changed.
    gpr::HessianSurrogate trial(hgp->types);
    append(trial);
    append(hgp->model);
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_hgp_fit_checked(gpr_hgp_t hgp, int optimize,
                        double* log_marginal_likelihood_out)
{
    GPR_TRY
    if (const int live = guard_hgp(__func__, hgp)) return live;
    if (hgp->model.observationCount() == 0) {
        return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    }
    if (!hgp->model.fit(optimize != 0)) {
        return fail(GPR_ERR_CHOLESKY,
                    "gpr_hgp_fit_checked: the covariance of the observations "
                    "does not factor");
    }
    if (log_marginal_likelihood_out) {
        *log_marginal_likelihood_out = hgp->model.logMarginalLikelihood();
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

int gpr_hgp_predict_checked(gpr_hgp_t hgp, const double* X, size_t X_len,
                            int n_points, int n_coords, double* E_out,
                            size_t E_len, double* G_out, size_t G_len,
                            double* H_out, size_t H_len, double* E_std_out,
                            size_t E_std_len)
{
    GPR_TRY
    if (const int live = guard_hgp(__func__, hgp)) return live;
    if (!X || !E_out || n_points <= 0 ||
        n_coords != 3 * hgp->model.atomCount()) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    const long long grid = extent_product(n_points, n_coords);
    const long long square = static_cast<long long>(n_coords) * n_coords;
    GPR_CHECK_EXTENT("X", X, X_len, grid);
    GPR_CHECK_EXTENT("E_out", E_out, E_len, n_points);
    if ((!G_out && G_len != 0) || (!H_out && H_len != 0) ||
        (!E_std_out && E_std_len != 0)) {
        return GPR_FAIL(GPR_ERR_INVALID_ARG);
    }
    if (G_out) GPR_CHECK_EXTENT("G_out", G_out, G_len, grid);
    if (H_out) GPR_CHECK_EXTENT("H_out", H_out, H_len, n_points * square);
    if (E_std_out) {
        GPR_CHECK_EXTENT("E_std_out", E_std_out, E_std_len, n_points);
    }
    if (!hgp->model.fitted()) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    std::vector<gpr::HessianSurrogatePrediction> found;
    found.reserve(static_cast<std::size_t>(n_points));
    for (Eigen::Index i = 0; i < n_points; ++i) {
        found.push_back(hgp->model.predict(
            Eigen::Map<const Eigen::VectorXd>(X + i * n_coords, n_coords),
            G_out != nullptr, H_out != nullptr, E_std_out != nullptr));
    }
    for (Eigen::Index i = 0; i < n_points; ++i) {
        const auto& one = found[static_cast<std::size_t>(i)];
        E_out[i] = one.energy;
        if (G_out) {
            Eigen::Map<Eigen::VectorXd>(G_out + i * n_coords, n_coords) =
                one.gradient;
        }
        if (H_out) {
            Eigen::Map<Eigen::MatrixXd>(H_out + i * square, n_coords,
                                        n_coords) = one.hessian;
        }
        if (E_std_out) E_std_out[i] = one.energy_deviation;
    }
    return GPR_SUCCESS;
    GPR_CATCH
}

}  // extern "C"

namespace gpr::capi::testing {

gpr::GaussianProcessRegression* nativeModel(gpr_model_t model) noexcept
{
    if (!model || !handle_is_live(live_handles().models, model) ||
        model->type != GPR_MODEL_GP || !model->initialized)
        return nullptr;
    return model->model.get();
}

int setHssvdBackend(gpr_model_t model, gpr_hssvd_backend_t selection)
{
    GPR_TRY
    if (const int live = guard_model(__func__, model)) return live;
    if (!model->trained) return GPR_FAIL(GPR_ERR_NOT_TRAINED);
    if (selection != GPR_HSSVD_BACKEND_DEFAULT &&
        selection != GPR_HSSVD_BACKEND_HSSVD &&
        selection != GPR_HSSVD_BACKEND_CHOLESKY)
        return fail(GPR_ERR_INVALID_ARG, "invalid HS-SVD backend selection");
    model->hssvd_backend = selection;
    model->model->setHssvdBackend(selection != GPR_HSSVD_BACKEND_CHOLESKY);
    model->model->updateModelWithFullData(model->training_data);
    if (!model->model->isDecomposedSuccessfully())
        return fail(GPR_ERR_CHOLESKY,
                    "conditioning on the training data failed after the "
                    "posterior backend changed");
    return GPR_SUCCESS;
    GPR_CATCH
}

}  // namespace gpr::capi::testing

namespace gpr::capi {

NebPosteriorFactorizations neb_posterior_factorizations(gpr_neb_t result)
{
    NebPosteriorFactorizations out;
    if (!result || !handle_is_live(live_handles().neb, result)) return out;
    out.hssvd = result->hssvd_factorizations;
    out.cholesky = result->cholesky_factorizations;
    return out;
}

}  // namespace gpr::capi
