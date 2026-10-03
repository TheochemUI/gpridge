// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_NEB_DEST_RGSADDLE_CLIENT_H_
#define GPR_NEB_DEST_RGSADDLE_CLIENT_H_

#include <cstdint>
#include <string>

#include "rgsaddle_c_abi.h"

namespace pot {
class ActiveGP;
}

namespace gpr {
class GaussianProcessRegression;
namespace neb {

/// dlopen client for dest librgsaddle. Path from the argument or
/// RGSADDLE_LIBRARY. ABI major must be 1.
class DestRgsaddleClient {
public:
    DestRgsaddleClient() = default;
    ~DestRgsaddleClient();
    DestRgsaddleClient(const DestRgsaddleClient&) = delete;
    DestRgsaddleClient& operator=(const DestRgsaddleClient&) = delete;

    bool load(const std::string& path = {});
    [[nodiscard]] bool loaded() const noexcept
    {
        return band_create_ != nullptr;
    }

    using Band = void*;
    using SellaMin = void*;
    using SellaSaddle = void*;
    using MinMode = void*;

    Band bandCreate(const gpr_rgsaddle_band_config_t* cfg, int64_t n_images,
                    int64_t n_atoms, const double* positions);
    int bandStep(Band band, gpr_rgsaddle_surface_fn surface, void* user,
                 gpr_rgsaddle_report_t* out);
    int bandPositions(Band band, double* out);
    int bandSetPositions(Band band, const double* positions);
    int bandReset(Band band);
    void bandFree(Band band);

    SellaMin sellaMinCreate(const gpr_rgsaddle_sella_min_config_t* cfg,
                            int64_t n_atoms, const double* position,
                            const double* masses);
    int sellaMinStep(SellaMin sess, gpr_rgsaddle_surface_fn surface, void* user,
                     gpr_rgsaddle_report_t* out);
    int sellaMinPosition(SellaMin sess, double* out);
    void sellaMinFree(SellaMin sess);

    SellaSaddle sellaSaddleCreate(const gpr_rgsaddle_sella_saddle_config_t* cfg,
                                  int64_t n_atoms, const double* position,
                                  const double* masses);
    int sellaSaddleStep(SellaSaddle sess, gpr_rgsaddle_surface_fn surface,
                        void* user, gpr_rgsaddle_report_t* out);
    int sellaSaddlePosition(SellaSaddle sess, double* out);
    void sellaSaddleFree(SellaSaddle sess);
    using Index1 = void*;
    Index1 index1Create(const gpr_rgsaddle_index1_config_t* cfg,
                        int64_t n_atoms, const double* position,
                        const double* hessian, const double* masses);
    int index1Step(Index1 sess, gpr_rgsaddle_surface_fn surface, void* user,
                   gpr_rgsaddle_report_t* out);
    int index1Position(Index1 sess, double* out);
    void index1Free(Index1 sess);
    [[nodiscard]] bool hasIndex1() const noexcept
    {
        return idx1_create_ != nullptr && idx1_step_ != nullptr &&
               idx1_pos_ != nullptr && idx1_free_ != nullptr;
    }
    [[nodiscard]] bool hasSellaSaddle() const noexcept
    {
        return ssad_create_ != nullptr;
    }

    MinMode minModeCreate(const gpr_rgsaddle_minmode_config_t* cfg,
                          int64_t n_atoms, const double* position,
                          const double* mode);
    int minModeStep(MinMode sess, gpr_rgsaddle_surface_fn surface, void* user,
                    gpr_rgsaddle_report_t* out);
    int minModePosition(MinMode sess, double* out);
    void minModeFree(MinMode sess);
    [[nodiscard]] bool hasMinMode() const noexcept
    {
        return mmode_create_ != nullptr;
    }

    [[nodiscard]] const std::string& lastMessage() const noexcept
    {
        return message_;
    }

    [[nodiscard]] bool hasKappaDimer() const noexcept
    {
        return kappa_force_ != nullptr;
    }
    int kappaDimerForce(const gpr_rgsaddle_kappa_config_t* config, int64_t dof,
                        const double* gradient, const double* mode,
                        int64_t n_excluded, const double* excluded,
                        gpr_rgsaddle_hessian_fn hessian, void* user,
                        double* force, gpr_rgsaddle_kappa_report_t* report);
    [[nodiscard]] uint32_t abiMajor() const noexcept
    {
        return major_;
    }
    [[nodiscard]] uint32_t abiMinor() const noexcept
    {
        return minor_;
    }

private:
    void* lib_ = nullptr;
    std::string message_;
    uint32_t major_ = 0;
    uint32_t minor_ = 0;

    using stamp_fn = int (*)(gpr_rgsaddle_version_t*);
    using band_create_fn = void* (*)(const gpr_rgsaddle_band_config_t*, int64_t,
                                     int64_t, const double*);
    using band_step_fn = int (*)(void*, gpr_rgsaddle_surface_fn, void*,
                                 gpr_rgsaddle_report_t*);
    using band_vec_fn = int (*)(void*, double*);
    using band_set_fn = int (*)(void*, const double*);
    using band_reset_fn = int (*)(void*);
    using band_free_fn = void (*)(void*);
    using smin_create_fn = void* (*)(const gpr_rgsaddle_sella_min_config_t*,
                                     int64_t, const double*, const double*);
    using smin_step_fn = int (*)(void*, gpr_rgsaddle_surface_fn, void*,
                                 gpr_rgsaddle_report_t*);
    using smin_pos_fn = int (*)(const void*, double*);
    using smin_free_fn = void (*)(void*);
    using ssad_create_fn = void* (*)(const gpr_rgsaddle_sella_saddle_config_t*,
                                     int64_t, const double*, const double*);
    using ssad_step_fn = int (*)(void*, gpr_rgsaddle_surface_fn, void*,
                                 gpr_rgsaddle_report_t*);
    using ssad_pos_fn = int (*)(const void*, double*);
    using ssad_free_fn = void (*)(void*);
    using idx1_create_fn = void* (*)(const gpr_rgsaddle_index1_config_t*,
                                     int64_t, const double*, const double*,
                                     const double*);
    using idx1_step_fn = int (*)(void*, gpr_rgsaddle_surface_fn, void*,
                                 gpr_rgsaddle_report_t*);
    using idx1_pos_fn = int (*)(const void*, double*);
    using idx1_free_fn = void (*)(void*);
    using mmode_create_fn = void* (*)(const gpr_rgsaddle_minmode_config_t*,
                                      int64_t, const double*, const double*);
    using mmode_step_fn = int (*)(void*, gpr_rgsaddle_surface_fn, void*,
                                  gpr_rgsaddle_report_t*);
    using mmode_pos_fn = int (*)(const void*, double*);
    using mmode_free_fn = void (*)(void*);

    band_create_fn band_create_ = nullptr;
    band_step_fn band_step_ = nullptr;
    band_vec_fn band_pos_ = nullptr;
    band_set_fn band_set_ = nullptr;
    band_reset_fn band_reset_ = nullptr;
    band_free_fn band_free_ = nullptr;
    smin_create_fn smin_create_ = nullptr;
    smin_step_fn smin_step_ = nullptr;
    smin_pos_fn smin_pos_ = nullptr;
    smin_free_fn smin_free_ = nullptr;
    ssad_create_fn ssad_create_ = nullptr;
    ssad_step_fn ssad_step_ = nullptr;
    ssad_pos_fn ssad_pos_ = nullptr;
    ssad_free_fn ssad_free_ = nullptr;
    idx1_create_fn idx1_create_ = nullptr;
    idx1_step_fn idx1_step_ = nullptr;
    idx1_pos_fn idx1_pos_ = nullptr;
    idx1_free_fn idx1_free_ = nullptr;
    mmode_create_fn mmode_create_ = nullptr;
    mmode_step_fn mmode_step_ = nullptr;
    mmode_pos_fn mmode_pos_ = nullptr;
    mmode_free_fn mmode_free_ = nullptr;
    using kappa_force_fn = int (*)(const gpr_rgsaddle_kappa_config_t*, int64_t,
                                   const double*, const double*, int64_t,
                                   const double*, gpr_rgsaddle_hessian_fn,
                                   void*, double*,
                                   gpr_rgsaddle_kappa_report_t*);
    kappa_force_fn kappa_force_ = nullptr;
};

/// ActiveGP as dest PointSurface. user is ActiveGpRgsaddleUser*.
/// dest gradients are dE/dx; ActiveGP force is -grad.
struct ActiveGpRgsaddleUser {
    pot::ActiveGP* gp = nullptr;
    const int* atomic_nrs = nullptr;
    const double* box = nullptr;
};

int activeGpRgsaddleSurface(void* user, gpr_rgsaddle_surface_request_t* req);

/// GP-NEB GaussianProcessRegression as dest PointSurface.
struct GprRgsaddleUser {
    gpr::GaussianProcessRegression* gp = nullptr;
};

int gprRgsaddleSurface(void* user, gpr_rgsaddle_surface_request_t* req);

}  // namespace neb
}  // namespace gpr

#endif
