// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "RgsaddleClient.h"

#include <dlfcn.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "../potentials/ActiveGP.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/optimization/SecantHessian.h"

namespace gpr {
namespace neb {

RgsaddleClient::~RgsaddleClient()
{
    unload();
}

void RgsaddleClient::unload() noexcept
{
    if (lib_ != nullptr) {
        dlclose(lib_);
        lib_ = nullptr;
    }
    band_create_ = nullptr;
    band_step_ = nullptr;
    band_pos_ = nullptr;
    band_set_ = nullptr;
    band_reset_ = nullptr;
    band_force_gate_ = nullptr;
    band_exp_precon_ = nullptr;
    band_free_ = nullptr;
    smin_create_ = nullptr;
    smin_step_ = nullptr;
    smin_pos_ = nullptr;
    smin_free_ = nullptr;
    ssad_create_ = nullptr;
    ssad_step_ = nullptr;
    ssad_pos_ = nullptr;
    ssad_free_ = nullptr;
    idx1_create_ = nullptr;
    idx1_step_ = nullptr;
    idx1_pos_ = nullptr;
    idx1_free_ = nullptr;
    mmode_create_ = nullptr;
    mmode_step_ = nullptr;
    mmode_pos_ = nullptr;
    mmode_free_ = nullptr;
    mmode_force_gate_ = nullptr;
    kappa_force_ = nullptr;
    idpp_fixed_path_ = nullptr;
    sidpp_alternating_path_ = nullptr;
    sidpp_alternating_inverse_path_ = nullptr;
    bofill_ = nullptr;
    major_ = 0;
    minor_ = 0;
}

bool RgsaddleClient::load(const std::string& path)
{
    unload();
    std::string resolved = path;
    if (resolved.empty()) {
        const char* env = std::getenv("RGSADDLE_LIBRARY");
        if (env != nullptr) resolved = env;
    }
    if (resolved.empty()) {
        message_ = "no library path: pass one or set RGSADDLE_LIBRARY";
        return false;
    }
    lib_ = dlopen(resolved.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (lib_ == nullptr) {
        const char* err = dlerror();
        message_ = err != nullptr ? err : "dlopen failed";
        return false;
    }
    auto* stamp = reinterpret_cast<stamp_fn>(dlsym(lib_, "rgsaddle_abi_stamp"));
    rgsaddle_version_t ver{0, 0};
    if (stamp == nullptr || stamp(&ver) != RGSADDLE_OK ||
        ver.major != RGSADDLE_ABI_MAJOR || ver.minor < kMinimumAbiMinor) {
        message_ = "rgsaddle requires ABI major 1 and minor 15 or later";
        unload();
        return false;
    }
    band_create_ =
        reinterpret_cast<band_create_fn>(dlsym(lib_, "rgsaddle_band_create"));
    band_step_ =
        reinterpret_cast<band_step_fn>(dlsym(lib_, "rgsaddle_band_step"));
    band_pos_ =
        reinterpret_cast<band_vec_fn>(dlsym(lib_, "rgsaddle_band_positions"));
    band_set_ = reinterpret_cast<band_set_fn>(
        dlsym(lib_, "rgsaddle_band_set_positions"));
    band_reset_ =
        reinterpret_cast<band_reset_fn>(dlsym(lib_, "rgsaddle_band_reset"));
    band_force_gate_ = reinterpret_cast<band_force_gate_fn>(
        dlsym(lib_, "rgsaddle_band_set_force_gate"));
    // ABI minor 22; optional, older libraries lack it.
    band_exp_precon_ = reinterpret_cast<band_exp_precon_fn>(
        dlsym(lib_, "rgsaddle_band_set_exp_precon"));
    band_free_ =
        reinterpret_cast<band_free_fn>(dlsym(lib_, "rgsaddle_band_free"));
    smin_create_ = reinterpret_cast<smin_create_fn>(
        dlsym(lib_, "rgsaddle_sella_min_create"));
    smin_step_ =
        reinterpret_cast<smin_step_fn>(dlsym(lib_, "rgsaddle_sella_min_step"));
    smin_pos_ = reinterpret_cast<smin_pos_fn>(
        dlsym(lib_, "rgsaddle_sella_min_position"));
    smin_free_ =
        reinterpret_cast<smin_free_fn>(dlsym(lib_, "rgsaddle_sella_min_free"));
    ssad_create_ = reinterpret_cast<ssad_create_fn>(
        dlsym(lib_, "rgsaddle_sella_saddle_create"));
    ssad_step_ = reinterpret_cast<ssad_step_fn>(
        dlsym(lib_, "rgsaddle_sella_saddle_step"));
    ssad_pos_ = reinterpret_cast<ssad_pos_fn>(
        dlsym(lib_, "rgsaddle_sella_saddle_position"));
    ssad_free_ = reinterpret_cast<ssad_free_fn>(
        dlsym(lib_, "rgsaddle_sella_saddle_free"));
    idx1_create_ =
        reinterpret_cast<idx1_create_fn>(dlsym(lib_, "rgsaddle_index1_create"));
    idx1_step_ =
        reinterpret_cast<idx1_step_fn>(dlsym(lib_, "rgsaddle_index1_step"));
    idx1_pos_ =
        reinterpret_cast<idx1_pos_fn>(dlsym(lib_, "rgsaddle_index1_position"));
    idx1_free_ =
        reinterpret_cast<idx1_free_fn>(dlsym(lib_, "rgsaddle_index1_free"));
    mmode_create_ = reinterpret_cast<mmode_create_fn>(
        dlsym(lib_, "rgsaddle_minmode_create"));
    mmode_step_ =
        reinterpret_cast<mmode_step_fn>(dlsym(lib_, "rgsaddle_minmode_step"));
    mmode_pos_ = reinterpret_cast<mmode_pos_fn>(
        dlsym(lib_, "rgsaddle_minmode_position"));
    mmode_free_ =
        reinterpret_cast<mmode_free_fn>(dlsym(lib_, "rgsaddle_minmode_free"));
    mmode_force_gate_ = reinterpret_cast<mmode_force_gate_fn>(
        dlsym(lib_, "rgsaddle_minmode_set_force_gate"));
    kappa_force_ = reinterpret_cast<kappa_force_fn>(
        dlsym(lib_, "rgsaddle_kappa_dimer_force"));
    idpp_fixed_path_ = reinterpret_cast<idpp_fixed_path_fn>(
        dlsym(lib_, "rgsaddle_idpp_fixed_path"));
    sidpp_alternating_path_ = reinterpret_cast<sidpp_alternating_path_fn>(
        dlsym(lib_, "rgsaddle_sidpp_alternating_path"));
    sidpp_alternating_inverse_path_ =
        reinterpret_cast<sidpp_alternating_path_fn>(
            dlsym(lib_, "rgsaddle_sidpp_alternating_inverse_distance_path"));
    bofill_ =
        reinterpret_cast<bofill_fn>(dlsym(lib_, "rgsaddle_hessian_bofill"));
    if (band_create_ == nullptr || band_step_ == nullptr ||
        band_pos_ == nullptr || band_set_ == nullptr ||
        band_reset_ == nullptr || band_free_ == nullptr ||
        band_force_gate_ == nullptr || smin_create_ == nullptr ||
        smin_step_ == nullptr || smin_pos_ == nullptr ||
        smin_free_ == nullptr) {
        message_ = "mandatory rgsaddle symbols missing";
        unload();
        return false;
    }
    major_ = ver.major;
    minor_ = ver.minor;
    message_.clear();
    return true;
}

int RgsaddleClient::idppFixedPath(int64_t n_images, int64_t n_atoms,
                                  const double* reactant, const double* product,
                                  const double* cell, const uint8_t* mask,
                                  int64_t max_iterations, double grad_tol,
                                  double max_move, double* out)
{
    if (!hasPathSeeds()) return -1;
    return idpp_fixed_path_(n_images, n_atoms, reactant, product, cell, mask,
                            max_iterations, grad_tol, max_move, out);
}

int RgsaddleClient::sidppAlternatingPath(
    bool inverse_distance, int64_t n_images, int64_t n_atoms,
    const double* reactant, const double* product, const double* cell,
    const uint8_t* mask, double alpha, int64_t short_iterations,
    int64_t final_iterations, double force_tol, double max_move, double spring,
    double* out)
{
    if (!hasPathSeeds()) return -1;
    auto* fn = inverse_distance ? sidpp_alternating_inverse_path_
                                : sidpp_alternating_path_;
    return fn(n_images, n_atoms, reactant, product, cell, mask, alpha,
              short_iterations, final_iterations, force_tol, max_move, spring,
              out);
}

int RgsaddleClient::hessianBofill(int64_t n, const double* step,
                                  const double* dgradient, double* hessian)
{
    if (bofill_ == nullptr) return -1;
    return bofill_(n, step, dgradient, hessian);
}

int RgsaddleClient::kappaDimerForce(const rgsaddle_kappa_config_t* config,
                                    int64_t dof, const double* gradient,
                                    const double* mode, int64_t n_excluded,
                                    const double* excluded,
                                    rgsaddle_hessian_fn hessian, void* user,
                                    double* force,
                                    rgsaddle_kappa_report_t* report)
{
    if (!loaded() || !hasKappaDimer()) return -1;
    return kappa_force_(config, dof, gradient, mode, n_excluded, excluded,
                        hessian, user, force, report);
}

RgsaddleClient::Band RgsaddleClient::bandCreate(
    const rgsaddle_band_config_t* cfg, int64_t n_images, int64_t n_atoms,
    const double* positions)
{
    if (!loaded() || cfg == nullptr) return nullptr;
    return band_create_(cfg, n_images, n_atoms, positions);
}

int RgsaddleClient::bandStep(Band band, rgsaddle_surface_fn surface, void* user,
                             rgsaddle_report_t* out)
{
    if (!loaded() || band == nullptr) return -1;
    return band_step_(band, surface, user, out);
}

int RgsaddleClient::bandPositions(Band band, double* out)
{
    if (!loaded() || band == nullptr) return -1;
    return band_pos_(band, out);
}

int RgsaddleClient::bandSetPositions(Band band, const double* positions)
{
    if (!loaded() || band == nullptr) return -1;
    return band_set_(band, positions);
}

int RgsaddleClient::bandReset(Band band)
{
    if (!loaded() || band == nullptr) return -1;
    return band_reset_(band);
}

int RgsaddleClient::bandSetForceGate(Band band, rgsaddle_force_gate_t gate)
{
    if (!loaded() || band == nullptr) return RGSADDLE_NULL_BAND;
    return band_force_gate_(band, gate);
}

bool RgsaddleClient::hasBandExpPrecon() const noexcept
{
    return loaded() && band_exp_precon_ != nullptr;
}

int RgsaddleClient::bandSetExpPrecon(Band band, double a, double c_stab,
                                     double mu, double r_cut_factor)
{
    if (!loaded() || band == nullptr) return RGSADDLE_NULL_BAND;
    if (band_exp_precon_ == nullptr) return RGSADDLE_INVALID_PARAMETER;
    return band_exp_precon_(band, a, c_stab, mu, r_cut_factor);
}

void RgsaddleClient::bandFree(Band band)
{
    if (loaded() && band != nullptr) band_free_(band);
}

RgsaddleClient::SellaMin RgsaddleClient::sellaMinCreate(
    const rgsaddle_sella_min_config_t* cfg, int64_t n_atoms,
    const double* position, const double* masses)
{
    if (!loaded() || cfg == nullptr) return nullptr;
    return smin_create_(cfg, n_atoms, position, masses);
}

int RgsaddleClient::sellaMinStep(SellaMin sess, rgsaddle_surface_fn surface,
                                 void* user, rgsaddle_report_t* out)
{
    if (!loaded() || sess == nullptr) return -1;
    return smin_step_(sess, surface, user, out);
}

int RgsaddleClient::sellaMinPosition(SellaMin sess, double* out)
{
    if (!loaded() || sess == nullptr) return -1;
    return smin_pos_(sess, out);
}

void RgsaddleClient::sellaMinFree(SellaMin sess)
{
    if (loaded() && sess != nullptr) smin_free_(sess);
}

RgsaddleClient::SellaSaddle RgsaddleClient::sellaSaddleCreate(
    const rgsaddle_sella_saddle_config_t* cfg, int64_t n_atoms,
    const double* position, const double* masses)
{
    if (!hasSellaSaddle() || cfg == nullptr) return nullptr;
    return ssad_create_(cfg, n_atoms, position, masses);
}

int RgsaddleClient::sellaSaddleStep(SellaSaddle sess,
                                    rgsaddle_surface_fn surface, void* user,
                                    rgsaddle_report_t* out)
{
    if (!hasSellaSaddle() || sess == nullptr) return -1;
    return ssad_step_(sess, surface, user, out);
}

int RgsaddleClient::sellaSaddlePosition(SellaSaddle sess, double* out)
{
    if (!hasSellaSaddle() || sess == nullptr) return -1;
    return ssad_pos_(sess, out);
}

RgsaddleClient::Index1 RgsaddleClient::index1Create(
    const rgsaddle_index1_config_t* cfg, int64_t n_atoms,
    const double* position, const double* hessian, const double* masses)
{
    if (!hasIndex1() || cfg == nullptr) return nullptr;
    return idx1_create_(cfg, n_atoms, position, hessian, masses);
}

int RgsaddleClient::index1Step(Index1 sess, rgsaddle_surface_fn surface,
                               void* user, rgsaddle_report_t* out)
{
    if (!hasIndex1() || sess == nullptr) return -1;
    return idx1_step_(sess, surface, user, out);
}

int RgsaddleClient::index1Position(Index1 sess, double* out)
{
    if (!hasIndex1() || sess == nullptr) return -1;
    return idx1_pos_(sess, out);
}

void RgsaddleClient::index1Free(Index1 sess)
{
    if (hasIndex1() && sess != nullptr) idx1_free_(sess);
}

void RgsaddleClient::sellaSaddleFree(SellaSaddle sess)
{
    if (hasSellaSaddle() && sess != nullptr) ssad_free_(sess);
}

RgsaddleClient::MinMode RgsaddleClient::minModeCreate(
    const rgsaddle_minmode_config_t* cfg, int64_t n_atoms,
    const double* position, const double* mode)
{
    if (!hasMinMode() || cfg == nullptr) return nullptr;
    return mmode_create_(cfg, n_atoms, position, mode);
}

int RgsaddleClient::minModeStep(MinMode sess, rgsaddle_surface_fn surface,
                                void* user, rgsaddle_report_t* out)
{
    if (!hasMinMode() || sess == nullptr) return -1;
    return mmode_step_(sess, surface, user, out);
}

int RgsaddleClient::minModePosition(MinMode sess, double* out)
{
    if (!hasMinMode() || sess == nullptr) return -1;
    return mmode_pos_(sess, out);
}

int RgsaddleClient::minModeSetForceGate(MinMode sess,
                                        rgsaddle_force_gate_t gate)
{
    if (!hasMinMode() || sess == nullptr) return RGSADDLE_NULL_SESSION;
    return mmode_force_gate_(sess, gate);
}

void RgsaddleClient::minModeFree(MinMode sess)
{
    if (hasMinMode() && sess != nullptr) mmode_free_(sess);
}

rgsaddle_status_t activeGpRgsaddleSurface(void* user,
                                          rgsaddle_surface_request_t* req)
{
    if (user == nullptr || req == nullptr || req->positions == nullptr ||
        req->energies == nullptr || req->gradients == nullptr ||
        req->n_images <= 0 || req->n_atoms <= 0) {
        return RGSADDLE_NULL_SESSION;
    }
    if (req->version.major != RGSADDLE_ABI_MAJOR) return RGSADDLE_NULL_SESSION;
    auto* ctx = static_cast<ActiveGpRgsaddleUser*>(user);
    if (ctx->gp == nullptr || ctx->atomic_nrs == nullptr)
        return RGSADDLE_NULL_SESSION;
    const long n_images = static_cast<long>(req->n_images);
    const long n_atoms = static_cast<long>(req->n_atoms);
    const long dof = 3 * n_atoms;
    std::vector<double> forces(static_cast<std::size_t>(dof));
    for (long im = 0; im < n_images; ++im) {
        const double* p = req->positions + im * dof;
        double* g = req->gradients + im * dof;
        double e = 0.0;
        double var = 0.0;
        const int rc = ctx->gp->force(n_atoms, p, ctx->atomic_nrs,
                                      forces.data(), &e, &var, ctx->box);
        if (rc != 0) return RGSADDLE_SURFACE_FAILED;
        req->energies[im] = e;
        for (long k = 0; k < dof; ++k)
            g[k] = -forces[static_cast<std::size_t>(k)];
    }
    return RGSADDLE_OK;
}

rgsaddle_status_t gprRgsaddleSurface(void* user,
                                     rgsaddle_surface_request_t* req)
{
    if (user == nullptr || req == nullptr || req->positions == nullptr ||
        req->energies == nullptr || req->gradients == nullptr ||
        req->n_images <= 0 || req->n_atoms <= 0) {
        return RGSADDLE_NULL_SESSION;
    }
    if (req->version.major != RGSADDLE_ABI_MAJOR) return RGSADDLE_NULL_SESSION;
    auto* ctx = static_cast<GprRgsaddleUser*>(user);
    if (ctx->gp == nullptr) return RGSADDLE_NULL_SESSION;
    const long n_images = static_cast<long>(req->n_images);
    const long n_atoms = static_cast<long>(req->n_atoms);
    const long dof = 3 * n_atoms;
    for (long im = 0; im < n_images; ++im) {
        const double* p = req->positions + im * dof;
        Observation probe;
        probe.R.resize(1, dof);
        for (long k = 0; k < dof; ++k)
            probe.R(0, k) = p[k];
        ctx->gp->calculatePotentialDispatched(probe);
        if (probe.E.size() < 1 || probe.G.cols() < dof)
            return RGSADDLE_NULL_SESSION;
        req->energies[im] = probe.E(0, 0);
        double* g = req->gradients + im * dof;
        for (long k = 0; k < dof; ++k)
            g[k] = probe.G(0, k);
    }
    return RGSADDLE_OK;
}

}  // namespace neb

namespace {

std::string& bofillLibraryOverride()
{
    static std::string path;
    return path;
}

#ifndef GPR_RGSADDLE_LIBNAME
#define GPR_RGSADDLE_LIBNAME "librgsaddle.so"
#endif

// One dlopen per path for the life of the process. A later Bofill update
// reuses the handle and the symbol. A missing file or a missing symbol
// stays a miss: the caller still reports that no runtime is loaded.
bool exportsHessianBofill(const std::string& path)
{
    if (path.empty()) return false;
    struct Opened {
        void* handle = nullptr;
        void* symbol = nullptr;
    };
    static std::mutex mu;
    static std::unordered_map<std::string, Opened> cache;
    std::lock_guard<std::mutex> lock(mu);
    if (const auto found = cache.find(path); found != cache.end())
        return found->second.symbol != nullptr;
    Opened opened;
    opened.handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (opened.handle != nullptr)
        opened.symbol = dlsym(opened.handle, "rgsaddle_hessian_bofill");
    const bool exports = opened.symbol != nullptr;
    cache.emplace(path, opened);
    return exports;
}

// Directory of the loaded image that contains this function. That is
// $ORIGIN of libgpr_optim, or of the executable when this code is linked
// into it. On macOS the same directory is @loader_path.
std::string loadedImageDirectory()
{
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&loadedImageDirectory), &info) == 0 ||
        info.dli_fname == nullptr)
        return {};
    return std::filesystem::path(info.dli_fname).parent_path().string();
}

std::string executableDirectory()
{
#if defined(__linux__)
    std::error_code error;
    const std::filesystem::path exe =
        std::filesystem::read_symlink("/proc/self/exe", error);
    if (error) return {};
    return exe.parent_path().string();
#elif defined(__APPLE__)
    char small[4096];
    uint32_t size = sizeof(small);
    if (_NSGetExecutablePath(small, &size) == 0)
        return std::filesystem::path(small).parent_path().string();
    std::string buffer(size, '\0');
    if (_NSGetExecutablePath(buffer.data(), &size) != 0) return {};
    return std::filesystem::path(buffer.c_str()).parent_path().string();
#else
    return {};
#endif
}

void addNamed(std::vector<std::string>& out, const std::string& directory)
{
    if (directory.empty()) return;
    out.push_back(
        (std::filesystem::path(directory) / GPR_RGSADDLE_LIBNAME).string());
}

// $ORIGIN / @loader_path first, then the executable's ../lib (a prefix
// whose binaries live in bin/ and libraries in lib/). The build-tree
// path is not in this list.
std::vector<std::string> originCandidates()
{
    std::vector<std::string> out;
    addNamed(out, loadedImageDirectory());
    const std::string executable = executableDirectory();
    addNamed(out, executable);
    if (!executable.empty()) {
        addNamed(out, (std::filesystem::path(executable) / ".." / "lib")
                          .lexically_normal()
                          .string());
    }
    return out;
}

std::string resolveBofillLibrary()
{
    if (!bofillLibraryOverride().empty()) return bofillLibraryOverride();
    if (const char* env = std::getenv("RGSADDLE_LIBRARY");
        env != nullptr && *env != '\0')
        return env;
    if (const char* harness = std::getenv("GPR_TEST_RGSADDLE_LIBRARY");
        harness != nullptr && *harness != '\0' && exportsHessianBofill(harness))
        return harness;
    // Installed copy next to this image, before the build-tree path. A
    // later link of librgsaddle uses the same order on the link line:
    // $ORIGIN, then $ORIGIN/../lib, then the build directory.
    for (const std::string& candidate: originCandidates()) {
        if (exportsHessianBofill(candidate)) return candidate;
    }
#ifdef GPR_RGSADDLE_CAPI
    if (GPR_RGSADDLE_CAPI[0] != '\0' && exportsHessianBofill(GPR_RGSADDLE_CAPI))
        return GPR_RGSADDLE_CAPI;
#endif
    return {};
}

}  // namespace

void optim::setBofillRgsaddleLibrary(const char* path)
{
    bofillLibraryOverride() = path == nullptr ? std::string() : path;
}

int optim::bofillThroughLoadedRgsaddle(std::int64_t n, double* hessian,
                                       const double* step,
                                       const double* gradient_change)
{
    if (n < 1 || hessian == nullptr || step == nullptr ||
        gradient_change == nullptr)
        return 0;
    static std::once_flag once;
    static neb::RgsaddleClient client;
    static bool loaded = false;
    std::call_once(once, [] {
        const std::string path = resolveBofillLibrary();
        loaded = !path.empty() && client.load(path);
    });
    if (!loaded || !client.hasHessianBofill()) return -1;
    const int status = client.hessianBofill(n, step, gradient_change, hessian);
    return status == RGSADDLE_OK ? 1 : 0;
}

}  // namespace gpr
