// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_NEB_RGSADDLE_CLIENT_H_
#define GPR_NEB_RGSADDLE_CLIENT_H_

#include <cstdint>
#include <string>
#include <vector>

#include "rgsaddle_c_abi.h"

namespace pot {
class ActiveGP;
}

namespace gpr {
class GaussianProcessRegression;
namespace neb {

/// dlopen client for dest librgsaddle. Path from the argument,
/// RGSADDLE_LIBRARY, or GPR_TEST_RGSADDLE_LIBRARY when that file exports
/// rgsaddle_irc_create. Requires the main ABI layouts from version 1.15.
class RgsaddleClient {
public:
    static constexpr uint32_t kMinimumAbiMinor = 15;
    RgsaddleClient() = default;
    ~RgsaddleClient();
    RgsaddleClient(const RgsaddleClient&) = delete;
    RgsaddleClient& operator=(const RgsaddleClient&) = delete;

    bool load(const std::string& path = {});
    [[nodiscard]] bool loaded() const noexcept
    {
        return band_create_ != nullptr;
    }

    using Band = RgsaddleBand*;
    using SellaMin = RgsaddleSellaMin*;
    using SellaSaddle = RgsaddleSellaSaddle*;
    using MinMode = RgsaddleMinMode*;

    Band bandCreate(const rgsaddle_band_config_t* cfg, int64_t n_images,
                    int64_t n_atoms, const double* positions);
    int bandStep(Band band, rgsaddle_surface_fn surface, void* user,
                 rgsaddle_report_t* out);
    int bandPositions(Band band, double* out);
    int bandSetPositions(Band band, const double* positions);
    int bandReset(Band band);
    int bandSetForceGate(Band band, rgsaddle_force_gate_t gate);
    /// rgsaddle_band_set_exp_precon (ABI minor 22) is in the library.
    [[nodiscard]] bool hasBandExpPrecon() const noexcept;
    /// Per-image exponential metric on the band solver. Nonpositive a,
    /// c_stab, r_cut_factor take the dest defaults; mu <= 0 is estimated.
    int bandSetExpPrecon(Band band, double a, double c_stab, double mu,
                         double r_cut_factor);
    void bandFree(Band band);

    SellaMin sellaMinCreate(const rgsaddle_sella_min_config_t* cfg,
                            int64_t n_atoms, const double* position,
                            const double* masses);
    int sellaMinStep(SellaMin sess, rgsaddle_surface_fn surface, void* user,
                     rgsaddle_report_t* out);
    int sellaMinPosition(SellaMin sess, double* out);
    void sellaMinFree(SellaMin sess);

    SellaSaddle sellaSaddleCreate(const rgsaddle_sella_saddle_config_t* cfg,
                                  int64_t n_atoms, const double* position,
                                  const double* masses);
    int sellaSaddleStep(SellaSaddle sess, rgsaddle_surface_fn surface,
                        void* user, rgsaddle_report_t* out);
    int sellaSaddlePosition(SellaSaddle sess, double* out);
    void sellaSaddleFree(SellaSaddle sess);
    using Index1 = RgsaddleIndex1*;
    Index1 index1Create(const rgsaddle_index1_config_t* cfg, int64_t n_atoms,
                        const double* position, const double* hessian,
                        const double* masses);
    int index1Step(Index1 sess, rgsaddle_surface_fn surface, void* user,
                   rgsaddle_report_t* out);
    int index1Position(Index1 sess, double* out);
    void index1Free(Index1 sess);
    [[nodiscard]] bool hasIndex1() const noexcept
    {
        return loaded() && idx1_create_ != nullptr && idx1_step_ != nullptr &&
               idx1_pos_ != nullptr && idx1_free_ != nullptr;
    }
    [[nodiscard]] bool hasSellaSaddle() const noexcept
    {
        return loaded() && ssad_create_ != nullptr && ssad_step_ != nullptr &&
               ssad_pos_ != nullptr && ssad_free_ != nullptr;
    }

    MinMode minModeCreate(const rgsaddle_minmode_config_t* cfg, int64_t n_atoms,
                          const double* position, const double* mode);
    int minModeStep(MinMode sess, rgsaddle_surface_fn surface, void* user,
                    rgsaddle_report_t* out);
    int minModePosition(MinMode sess, double* out);
    int minModeSetForceGate(MinMode sess, rgsaddle_force_gate_t gate);
    void minModeFree(MinMode sess);
    [[nodiscard]] bool hasMinMode() const noexcept
    {
        return loaded() && mmode_create_ != nullptr && mmode_step_ != nullptr &&
               mmode_pos_ != nullptr && mmode_free_ != nullptr &&
               mmode_force_gate_ != nullptr;
    }

    using Irc = RgsaddleIrc*;
    /// rgsaddle_irc_create, rgsaddle_irc_step and rgsaddle_irc_set_direction.
    [[nodiscard]] bool hasIrc() const noexcept
    {
        return loaded() && irc_create_ != nullptr && irc_step_ != nullptr &&
               irc_set_direction_ != nullptr && irc_free_ != nullptr;
    }
    /// rgsaddle_irc_create_from_surface. The Lanczos kick needs it.
    [[nodiscard]] bool hasIrcFromSurface() const noexcept
    {
        return hasIrc() && irc_create_from_surface_ != nullptr;
    }
    /// rgsaddle_irc_set_lengths. Adaptive Morokuma, the separate kick
    /// length and the mass-weighted force gate arrived with this symbol.
    [[nodiscard]] bool hasIrcControls() const noexcept
    {
        return hasIrc() && irc_set_lengths_ != nullptr;
    }
    int ircSetLengths(Irc session, double kick, double max_step,
                      double min_step, int adaptive);
    Irc ircCreate(const rgsaddle_irc_config_t* cfg, int64_t n_atoms,
                  const double* saddle, const double* masses,
                  const double* mode);
    Irc ircCreateFromSurface(const rgsaddle_irc_config_t* cfg, int64_t n_atoms,
                             const double* saddle, const double* masses,
                             const double* seed, rgsaddle_surface_fn surface,
                             void* user);
    int ircStep(Irc session, rgsaddle_surface_fn surface, void* user,
                rgsaddle_report_t* out);
    int ircPosition(const Irc session, double* out);
    int ircSetDirection(Irc session, int32_t direction);
    int ircReset(Irc session);
    void ircFree(Irc session);

    [[nodiscard]] const std::string& lastMessage() const noexcept
    {
        return message_;
    }

    /// The IDPP and alternating S-IDPP path seeds (ABI minor 71) are in
    /// the library.
    [[nodiscard]] bool hasPathSeeds() const noexcept
    {
        return loaded() && idpp_fixed_path_ != nullptr &&
               sidpp_alternating_path_ != nullptr &&
               sidpp_alternating_inverse_path_ != nullptr;
    }
    /// rgsaddle_idpp_fixed_path. `mask` is NULL or one byte per atom, 1 for
    /// an atom held at the reactant coordinates. `out` holds n_images rows.
    int idppFixedPath(int64_t n_images, int64_t n_atoms, const double* reactant,
                      const double* product, const double* cell,
                      const uint8_t* mask, int64_t max_iterations,
                      double grad_tol, double max_move, double* out);
    /// rgsaddle_sidpp_alternating_path, or its inverse-distance variant.
    int sidppAlternatingPath(bool inverse_distance, int64_t n_images,
                             int64_t n_atoms, const double* reactant,
                             const double* product, const double* cell,
                             const uint8_t* mask, double alpha,
                             int64_t short_iterations, int64_t final_iterations,
                             double force_tol, double max_move, double spring,
                             double* out);

    [[nodiscard]] bool hasKappaDimer() const noexcept
    {
        return loaded() && kappa_force_ != nullptr;
    }
    int kappaDimerForce(const rgsaddle_kappa_config_t* config, int64_t dof,
                        const double* gradient, const double* mode,
                        int64_t n_excluded, const double* excluded,
                        rgsaddle_hessian_fn hessian, void* user, double* force,
                        rgsaddle_kappa_report_t* report);
    /// rgsaddle_hessian_bofill. Optional: an older library may omit it.
    [[nodiscard]] bool hasHessianBofill() const noexcept
    {
        return bofill_ != nullptr;
    }
    /// Returns the runtime status, or -1 when the symbol was not loaded.
    /// `hessian` is row-major n by n and is updated only on success.
    int hessianBofill(int64_t n, const double* step, const double* dgradient,
                      double* hessian);
    [[nodiscard]] uint32_t abiMajor() const noexcept
    {
        return major_;
    }
    [[nodiscard]] uint32_t abiMinor() const noexcept
    {
        return minor_;
    }

private:
    void unload() noexcept;
    void* lib_ = nullptr;
    std::string message_;
    uint32_t major_ = 0;
    uint32_t minor_ = 0;

    using stamp_fn = decltype(&rgsaddle_abi_stamp);
    using band_create_fn = decltype(&rgsaddle_band_create);
    using band_step_fn = decltype(&rgsaddle_band_step);
    using band_vec_fn = decltype(&rgsaddle_band_positions);
    using band_set_fn = decltype(&rgsaddle_band_set_positions);
    using band_reset_fn = decltype(&rgsaddle_band_reset);
    using band_force_gate_fn = decltype(&rgsaddle_band_set_force_gate);
    using band_exp_precon_fn = decltype(&rgsaddle_band_set_exp_precon);
    using band_free_fn = decltype(&rgsaddle_band_free);
    using smin_create_fn = decltype(&rgsaddle_sella_min_create);
    using smin_step_fn = decltype(&rgsaddle_sella_min_step);
    using smin_pos_fn = decltype(&rgsaddle_sella_min_position);
    using smin_free_fn = decltype(&rgsaddle_sella_min_free);
    using ssad_create_fn = decltype(&rgsaddle_sella_saddle_create);
    using ssad_step_fn = decltype(&rgsaddle_sella_saddle_step);
    using ssad_pos_fn = decltype(&rgsaddle_sella_saddle_position);
    using ssad_free_fn = decltype(&rgsaddle_sella_saddle_free);
    using idx1_create_fn = decltype(&rgsaddle_index1_create);
    using idx1_step_fn = decltype(&rgsaddle_index1_step);
    using idx1_pos_fn = decltype(&rgsaddle_index1_position);
    using idx1_free_fn = decltype(&rgsaddle_index1_free);
    using mmode_create_fn = decltype(&rgsaddle_minmode_create);
    using mmode_step_fn = decltype(&rgsaddle_minmode_step);
    using mmode_pos_fn = decltype(&rgsaddle_minmode_position);
    using mmode_free_fn = decltype(&rgsaddle_minmode_free);
    using mmode_force_gate_fn = decltype(&rgsaddle_minmode_set_force_gate);
    using kappa_force_fn = decltype(&rgsaddle_kappa_dimer_force);
    using idpp_fixed_path_fn = decltype(&rgsaddle_idpp_fixed_path);
    using sidpp_alternating_path_fn =
        decltype(&rgsaddle_sidpp_alternating_path);
    using bofill_fn = decltype(&rgsaddle_hessian_bofill);
    using irc_create_fn = decltype(&rgsaddle_irc_create);
    using irc_create_from_surface_fn =
        decltype(&rgsaddle_irc_create_from_surface);
    using irc_step_fn = decltype(&rgsaddle_irc_step);
    using irc_pos_fn = decltype(&rgsaddle_irc_position);
    using irc_set_direction_fn = decltype(&rgsaddle_irc_set_direction);
    using irc_reset_fn = decltype(&rgsaddle_irc_reset);
    using irc_free_fn = decltype(&rgsaddle_irc_free);
    using irc_set_lengths_fn = decltype(&rgsaddle_irc_set_lengths);

    band_create_fn band_create_ = nullptr;
    band_step_fn band_step_ = nullptr;
    band_vec_fn band_pos_ = nullptr;
    band_set_fn band_set_ = nullptr;
    band_reset_fn band_reset_ = nullptr;
    band_force_gate_fn band_force_gate_ = nullptr;
    band_exp_precon_fn band_exp_precon_ = nullptr;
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
    mmode_force_gate_fn mmode_force_gate_ = nullptr;
    kappa_force_fn kappa_force_ = nullptr;
    idpp_fixed_path_fn idpp_fixed_path_ = nullptr;
    sidpp_alternating_path_fn sidpp_alternating_path_ = nullptr;
    sidpp_alternating_path_fn sidpp_alternating_inverse_path_ = nullptr;
    bofill_fn bofill_ = nullptr;
    irc_create_fn irc_create_ = nullptr;
    irc_create_from_surface_fn irc_create_from_surface_ = nullptr;
    irc_step_fn irc_step_ = nullptr;
    irc_pos_fn irc_pos_ = nullptr;
    irc_set_direction_fn irc_set_direction_ = nullptr;
    irc_reset_fn irc_reset_ = nullptr;
    irc_free_fn irc_free_ = nullptr;
    irc_set_lengths_fn irc_set_lengths_ = nullptr;
};

/// ActiveGP as dest PointSurface. user is ActiveGpRgsaddleUser*.
/// dest gradients are dE/dx; ActiveGP force is -grad.
struct ActiveGpRgsaddleUser {
    pot::ActiveGP* gp = nullptr;
    const int* atomic_nrs = nullptr;
    const double* box = nullptr;
};

rgsaddle_status_t activeGpRgsaddleSurface(void* user,
                                          rgsaddle_surface_request_t* req);

/// GP-NEB GaussianProcessRegression as dest PointSurface.
struct GprRgsaddleUser {
    gpr::GaussianProcessRegression* gp = nullptr;
};

rgsaddle_status_t gprRgsaddleSurface(void* user,
                                     rgsaddle_surface_request_t* req);

/// @brief Absolute librgsaddle paths the Bofill search would dlopen.
/// `loaded_image` is a dladdr name and `executable` is the process image.
/// Either may be relative. A directory that cannot be made absolute is
/// omitted, and a relative path is not tried.
std::vector<std::string> bofillOriginCandidates(const std::string& loaded_image,
                                                const std::string& executable);

}  // namespace neb
}  // namespace gpr

#endif
