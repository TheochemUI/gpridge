// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_TESTS_SUPPORT_CUH2_TWO_POINT_H_
#define GPR_TESTS_SUPPORT_CUH2_TWO_POINT_H_

#include "backend/Macros.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "managers/io/FileManager.h"

namespace gpr {
namespace tests {

inline Observation twoPointCuH2()
{
    Observation train;
    train.R.resize(2, 6);
    train.E.resize(1, 2);
    train.G.resize(2, 6);
    train.R << 8.98237316483057, 9.93723083577204, 7.89441632385049,
        7.65248322727496, 9.95590549457398, 7.87787958998366, 8.97856277303058,
        9.93211628067229, 7.89882761414426, 7.64888749663556, 9.95517051512886,
        7.87274215046670;
    train.E << 0.0, 370.498489473903e-6;
    train.G << 22.2174753484639e-3, -22.2402530044595e-3, 18.5353722102027e-3,
        -17.3837548235882e-3, 21.9137885404279e-3, -25.8161071576406e-3,
        21.4452456338877e-3, -33.1231900862804e-3, 28.3157675762483e-3,
        -15.8030003032378e-3, 20.8628464314946e-3, -38.3251019392285e-3;
    return train;
}

inline AtomsConfiguration cuH2Config(const Observation& train)
{
    AtomsConfiguration cfg;
    io::FileManager io_manager;
    cfg.atoms_froz_active.positions.resize(1, 26 * 3);
    cfg.atoms_froz_active.type.resize(1, 26);
    cfg.atoms_mov.resize(2);
    cfg.atomicNrs.resize(1, 2);
    cfg.atomicNrs << 1, 1;
    cfg.pairtype.resize(2, 2);
    io_manager.readFromPlainFile(
        "tests/reference/gpr/ml/ConfigurationFrozen.dat",
        cfg.atoms_froz_active.positions);
    cfg.atoms_mov.type.setConstant(0);
    cfg.atoms_mov.positions = train.R.topRows(1);
    cfg.atoms_froz_active.type.setConstant(1);
    cfg.pairtype(0, 0) = 0;
    cfg.pairtype(0, 1) = 1;
    cfg.pairtype(1, 0) = 1;
    cfg.pairtype(1, 1) = EMPTY;
    cfg.n_pt = 2;
    return cfg;
}

/// Atomic numbers for the whole slab: 26 frozen Cu, then the two moving H.
/// is_frozen and atomicNrs have the same length, as a loaded configuration
/// stores them. The kernel geometry is left as cuH2Config set it.
inline void setCuH2FullSlabSpecies(AtomsConfiguration& cfg)
{
    constexpr int n_cu = 26;
    constexpr int n_h = 2;
    cfg.is_frozen.resize(1, n_cu + n_h);
    cfg.atomicNrs.resize(1, n_cu + n_h);
    for (int atom = 0; atom < n_cu; ++atom) {
        cfg.is_frozen(0, atom) = static_cast<std::uint8_t>(FROZEN_ATOM);
        cfg.atomicNrs(0, atom) = 29;
    }
    for (int atom = 0; atom < n_h; ++atom) {
        cfg.is_frozen(0, n_cu + atom) = static_cast<std::uint8_t>(MOVING_ATOM);
        cfg.atomicNrs(0, n_cu + atom) = 1;
    }
}

inline void configureCuH2Kernel(GaussianProcessRegression& model,
                                const AtomsConfiguration& cfg)
{
    model.getLikGaussian().setSigma2(10.0e-9);
    model.getConstantCovarianceFunction().setConstSigma2(1.0);
    model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    model.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955;
    model.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-3;
    model.getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-6);
    model.getSexpAtCovarianceFunction().setConfInfo(cfg);
    model.setJitterSigma2(0.0);
}

/// Public-API Cholesky fit of the two-row CuH2 observation. The
/// geometries are two moving H atoms against the frozen Cu slab; a
/// two-atom n_pt=1 config cannot distinguish the rows and the
/// posterior collapses to the energy mean.
inline void fitCuH2Cholesky(GaussianProcessRegression& model,
                            const Observation& train)
{
    InputParameters params;
    const AtomsConfiguration cfg = cuH2Config(train);
    model.initialize(params, cfg);
    model.setHssvdBackend(false);
    model.setDisableOutputNormalization(true);
    GPRSetup setup;
    setup.jitter_sigma2 = 0.0;
    model.setParameters(setup);
    configureCuH2Kernel(model, cfg);
    model.updateModelWithFullData(train);
}

}  // namespace tests
}  // namespace gpr

#endif
