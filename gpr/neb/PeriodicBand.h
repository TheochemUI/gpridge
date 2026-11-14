// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file PeriodicBand.h
 * @brief The periodic local band as GPLocalBand and the C periodic entry run it.
 *
 * The gp_local_* knobs stay on GPNEBConfig. This header records the choices
 * a periodic slab makes on top of them: uniform springs, a linear path, the
 * whole band under the force tolerance, and the run defaults. The C function
 * gpr_periodic_band_config_defaults and the Python GPLocalBand both start
 * here.
 */

#ifndef GPR_NEB_PERIODIC_BAND_H_
#define GPR_NEB_PERIODIC_BAND_H_

#include "gpr/neb/GPNEB.h"

namespace gpr::neb {

/// Images between the endpoints. GPLocalBand's constructor default.
inline constexpr int kPeriodicBandImages = 8;

/// Force tolerance of GPLocalBand.run, eV/Angstrom.
inline constexpr double kPeriodicBandFmax = 0.05;

/// Outer-iteration budget of GPLocalBand.run.
inline constexpr int kPeriodicBandSteps = 1000;

/// Largest per-atom step of one band move, Angstrom. GPLocalBand's
/// constructor default, wider than the gprn L-BFGS cap.
inline constexpr double kPeriodicBandMaxMove = 0.2;

/// How the initial path is built.
enum class PeriodicBandInitial { Linear = 0, Idpp = 1, Sidpp = 2 };

/// GPNEBConfig of a periodic local band before the geometry is attached.
inline GPNEBConfig periodicBandConfig()
{
    GPNEBConfig cfg;
    cfg.mode = NEBMode::GP_LOCAL;
    cfg.conv_tol = kPeriodicBandFmax;
    cfg.max_outer_iter = kPeriodicBandSteps;
    cfg.spring_constant_min = cfg.spring_constant;
    cfg.climbing_image = true;
    cfg.climbing_image_converged_only = false;
    cfg.lbfgs_max_move = kPeriodicBandMaxMove;
    cfg.use_idpp = false;
    cfg.use_sidpp = false;
    cfg.remove_molecular_rigid_motion = false;
    cfg.verbose = false;
    cfg.force_stop_certificate = false;
    return cfg;
}

/// The numbers a caller reads without building a band.
struct PeriodicBandDefaults {
    int n_images = kPeriodicBandImages;
    double fmax = kPeriodicBandFmax;
    int steps = kPeriodicBandSteps;
    double max_move = kPeriodicBandMaxMove;
    double spring_constant = 0.0;
    bool climb = true;
    unsigned seed = 0;
    bool verbose = false;
    GPNEBConfig config{};

    static PeriodicBandDefaults make()
    {
        PeriodicBandDefaults out;
        out.config = periodicBandConfig();
        out.spring_constant = out.config.spring_constant;
        out.climb = out.config.climbing_image;
        out.seed = out.config.seed;
        out.verbose = out.config.verbose;
        out.fmax = out.config.conv_tol;
        out.steps = out.config.max_outer_iter;
        out.max_move = out.config.lbfgs_max_move;
        out.n_images = kPeriodicBandImages;
        return out;
    }
};

}  // namespace gpr::neb

#endif  // GPR_NEB_PERIODIC_BAND_H_
