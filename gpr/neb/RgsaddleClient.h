// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_NEB_RGSADDLE_CLIENT_H_
#define GPR_NEB_RGSADDLE_CLIENT_H_

#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

#include "../../backend/Macros.h"
#include "../Enums.h"
#include "rgsaddle_c_abi.h"

namespace pot {
class ActiveGP;
}

namespace gpr {
class GaussianProcessRegression;
namespace neb {

/// @brief Map the selected convergence norm to the linked solver's force gate.
constexpr rgsaddle_force_gate_t rgsaddleForceGate(ConvergenceNormType norm)
{
    switch (norm) {
        case ConvergenceNormType::L2_NORM:
            return RGSADDLE_FORCE_L2;
        case ConvergenceNormType::LINF_NORM:
            return RGSADDLE_FORCE_LINF;
        case ConvergenceNormType::MAX_FORCE_ON_ATOM:
            return RGSADDLE_FORCE_MAX_ATOM;
    }
    throw std::invalid_argument("invalid convergence force norm");
}

/// @brief Controls for the rgsaddle IDPP and alternating S-IDPP kernels.
struct PathSeed {
    enum class Kind { Idpp, Sidpp, SidppInverseDistance };
    Kind kind = Kind::Sidpp;
    int max_iter = 500;
    double force_tol = 0.01;
    double step_size = 0.05;
    double spring = 1.0;
    double alpha = 0.33;
    int relax_steps = 100;

    /// @brief Per-image L-BFGS on the pair potential.
    static constexpr PathSeed idpp()
    {
        return {.kind = Kind::Idpp, .max_iter = 200, .step_size = 0.1};
    }

    /// @brief Relax the entire chain by skipping insertion-stage relaxation.
    static constexpr PathSeed collective(double spring)
    {
        return {.spring = spring, .relax_steps = 0};
    }
};

/// Call site for the linked librgsaddle. The library is a build
/// dependency, so the symbols are bound at link time. `load` checks the
/// ABI stamp and ignores a path.
class RgsaddleClient {
public:
    static constexpr uint32_t kMinimumAbiMinor = GPR_RGSADDLE_MIN_ABI_MINOR;
    RgsaddleClient();
    ~RgsaddleClient() = default;
    RgsaddleClient(const RgsaddleClient&) = delete;
    RgsaddleClient& operator=(const RgsaddleClient&) = delete;

    /// @brief Check the linked ABI once before using stateless kernels.
    static void requireCompatible();
    bool load(const std::string& path = {});
    [[nodiscard]] bool loaded() const noexcept
    {
        return major_ == RGSADDLE_ABI_MAJOR && minor_ >= kMinimumAbiMinor;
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
    [[nodiscard]] bool hasBandExpPrecon() const noexcept
    {
        return loaded();
    }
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

    /// @brief Fill default automatic-topology controls for internal Sella.
    int topologyConfigDefault(rgsaddle_topology_config_t* out) const;
    SellaSaddle sellaSaddleCreate(const rgsaddle_sella_saddle_config_t* cfg,
                                  int64_t n_atoms, const double* position,
                                  const double* masses);
    /// @brief Create a Sella saddle session in automatic redundant internals.
    SellaSaddle sellaSaddleCreateAutoInternal(
        const rgsaddle_sella_saddle_config_t* cfg, int64_t n_atoms,
        const double* position, const double* masses, const uint8_t* elements,
        const double* cell = nullptr,
        const rgsaddle_topology_config_t* topology = nullptr);
    /// @brief Create a Sella saddle session in automatic active-region
    /// redundant internals with frozen atoms held fixed (ABI minor 88).
    SellaSaddle sellaSaddleCreateAutoInternalFrozen(
        const rgsaddle_sella_saddle_config_t* cfg, int64_t n_atoms,
        const double* position, const double* masses, const uint8_t* elements,
        const double* cell = nullptr, const uint8_t* fixed = nullptr,
        const rgsaddle_topology_config_t* topology = nullptr);
    /// @brief Register an analytic Cartesian HVP callback on a Sella saddle.
    int sellaSaddleSetHvp(SellaSaddle sess, rgsaddle_minmode_hvp_fn hvp,
                          void* user, int64_t n_dof);
    /// @brief Seed a Cartesian or internal Sella saddle session with a mode.
    int sellaSaddleSeedMode(SellaSaddle sess, const double* mode,
                            double curvature);
    /// @brief Set restricted-step kind on a Sella saddle session.
    int sellaSaddleSetRestricted(SellaSaddle sess, int32_t restricted);
    int sellaSaddleStep(SellaSaddle sess, rgsaddle_surface_fn surface,
                        void* user, rgsaddle_report_t* out);
    int sellaSaddlePosition(SellaSaddle sess, double* out);
    void sellaSaddleFree(SellaSaddle sess);
    /// @brief Fill default block-Lanczos saddle-index check controls.
    int saddleCheckDefault(rgsaddle_saddle_check_t* out) const;
    /// @brief Certify one geometry with block-Lanczos and optional Ritz modes.
    int saddleIndexWithModes(const rgsaddle_saddle_check_t* check,
                             int64_t n_atoms, const double* position,
                             const double* gradient, const double* mode,
                             const uint8_t* fixed, rgsaddle_surface_fn surface,
                             void* user, rgsaddle_minmode_hvp_fn hvp,
                             void* hvp_user, rgsaddle_saddle_index_t* out,
                             double* curvatures, int64_t capacity,
                             double* modes, int64_t mode_capacity) const;
    /// @brief Certify one geometry with batched block-Lanczos surface requests
    /// and/or a batched analytic HVP callback (ABI minor 88).
    int saddleIndexWithModesBatched(
        const rgsaddle_saddle_check_t* check, int64_t n_atoms,
        const double* position, const double* gradient, const double* mode,
        const uint8_t* fixed, rgsaddle_surface_fn surface, void* user,
        rgsaddle_minmode_hvp_batch_fn hvp_batch, void* hvp_user,
        rgsaddle_saddle_index_t* out, double* curvatures, int64_t capacity,
        double* modes, int64_t mode_capacity) const;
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
        return loaded();
    }
    [[nodiscard]] bool hasSellaSaddle() const noexcept
    {
        return loaded();
    }
    /// @brief Automatic redundant-internal Sella sessions (ABI minor 86).
    [[nodiscard]] bool hasSellaAutoInternal() const noexcept
    {
        return loaded();
    }
    /// @brief Frozen active-region auto-internal Sella sessions (ABI minor 88).
    [[nodiscard]] bool hasSellaAutoInternalFrozen() const noexcept
    {
        return loaded();
    }
    /// @brief Block-Lanczos index certification with Ritz modes (ABI minor 86).
    [[nodiscard]] bool hasSaddleIndexModes() const noexcept
    {
        return loaded();
    }
    /// @brief Batched block-Lanczos index certification (ABI minor 88).
    [[nodiscard]] bool hasSaddleIndexBatched() const noexcept
    {
        return loaded();
    }
    /// @brief Zero-copy DLPack device-buffer stepping (ABI minor 87).
    [[nodiscard]] bool hasDlpackStepping() const noexcept
    {
        return loaded();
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
        return loaded();
    }

    using Irc = RgsaddleIrc*;
    /// rgsaddle_irc_create, rgsaddle_irc_step and rgsaddle_irc_set_direction
    /// are in the linked library.
    [[nodiscard]] bool hasIrc() const noexcept
    {
        return loaded();
    }
    /// rgsaddle_irc_create_from_surface. The Lanczos kick needs it.
    [[nodiscard]] bool hasIrcFromSurface() const noexcept
    {
        return loaded();
    }
    /// rgsaddle_irc_set_lengths. Adaptive Morokuma, the separate kick
    /// length and the mass-weighted force gate are in the linked library.
    [[nodiscard]] bool hasIrcControls() const noexcept
    {
        return loaded();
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
        return loaded();
    }
    /// @brief Seed a full row-major band, preserving both endpoints.
    Coord seedPath(const Eigen::VectorXd& initial,
                   const Eigen::VectorXd& final_state, int n_intermediate,
                   int n_atoms, const PathSeed& seed,
                   std::span<const char> moving_atoms = {},
                   const std::array<double, 9>* cell = nullptr);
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
        return loaded();
    }
    int kappaDimerForce(const rgsaddle_kappa_config_t* config, int64_t dof,
                        const double* gradient, const double* mode,
                        int64_t n_excluded, const double* excluded,
                        rgsaddle_hessian_fn hessian, void* user, double* force,
                        rgsaddle_kappa_report_t* report);
    /// rgsaddle_hessian_bofill is in the linked library.
    [[nodiscard]] bool hasHessianBofill() const noexcept
    {
        return loaded();
    }
    /// Row-major n by n Hessian, updated only when the runtime accepts.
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
    /// 1 when the last created order-one session is Sella, 2 when it is
    /// the index-1 Newton session. 0 before either create succeeds.
    [[nodiscard]] int orderOneSessionKind() const noexcept
    {
        return order_one_kind_;
    }

private:
    std::string message_;
    uint32_t major_ = 0;
    uint32_t minor_ = 0;
    int order_one_kind_ = 0;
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

/// @brief Analytic Cartesian GP mean-Hessian HVP callback for rgsaddle.
int gprRgsaddleHvp(void* user, int64_t n_dof, const double* position,
                   const double* vector, double* action);

/// @brief Batched analytic Cartesian GP mean-Hessian HVP callback for rgsaddle.
int gprRgsaddleHvpBatch(void* user, int64_t n_dirs, int64_t n_dof,
                        const double* position, const double* directions,
                        double* actions);

}  // namespace neb
}  // namespace gpr

#endif
