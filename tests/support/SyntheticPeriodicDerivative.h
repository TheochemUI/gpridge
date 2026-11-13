// SPDX-License-Identifier: MIT
// A periodic derivative GP with every atom moving and cutoff 0.
#ifndef GPR_TESTS_SUPPORT_SYNTHETIC_PERIODIC_DERIVATIVE_H_
#define GPR_TESTS_SUPPORT_SYNTHETIC_PERIODIC_DERIVATIVE_H_

#include <cmath>
#include <limits>
#include <stdexcept>

#include "gpr/auxiliary/AdditionalFunctionality.h"
#include "gpr/ml/GaussianProcessRegression.h"

namespace gpr {
namespace tests {

struct SyntheticPeriodicDerivative {
    AtomsConfiguration configuration;
    EigenMatrix x;
    Eigen::VectorXd indices;
    Eigen::VectorXd y;
    Eigen::Index n_atoms = 0;
    Eigen::Index n_conf = 0;
    Eigen::Index dof = 0;
};

/// Grid of one element in a cubic cell. Perturbations stay far from a
/// minimum-image collision. Targets are a smooth function of the coordinates.
inline SyntheticPeriodicDerivative makeSyntheticPeriodicDerivative(
    Eigen::Index n_atoms, Eigen::Index n_conf)
{
    if (n_atoms < 2 || n_conf < 1)
        throw std::invalid_argument("synthetic system needs atoms and rows");
    SyntheticPeriodicDerivative system;
    system.n_atoms = n_atoms;
    system.n_conf = n_conf;
    system.dof = 3 * n_atoms;
    auto& configuration = system.configuration;
    configuration.atoms_mov.type.resize(1, n_atoms);
    configuration.atoms_mov.type.setZero();
    configuration.pairtype.resize(1, 1);
    configuration.pairtype(0, 0) = 0;
    configuration.n_pt = 1;
    configuration.pair_cutoff = 0.0;
    configuration.pair_cutoff_width = 0.0;

    const int edge =
        static_cast<int>(std::ceil(std::cbrt(static_cast<double>(n_atoms))));
    const double spacing = 2.15;
    const double cell = static_cast<double>(edge + 2) * spacing;
    configuration.cell[0] = cell;
    configuration.cell[4] = cell;
    configuration.cell[8] = cell;

    Eigen::RowVectorXd base(system.dof);
    Eigen::Index filled = 0;
    for (int iz = 0; iz < edge && filled < n_atoms; ++iz)
        for (int iy = 0; iy < edge && filled < n_atoms; ++iy)
            for (int ix = 0; ix < edge && filled < n_atoms; ++ix, ++filled) {
                base(3 * filled) = (ix + 1) * spacing;
                base(3 * filled + 1) = (iy + 1) * spacing;
                base(3 * filled + 2) = (iz + 1) * spacing;
            }
    if (filled != n_atoms)
        throw std::runtime_error("synthetic grid did not place every atom");

    gpr::Observation observation;
    observation.R.resize(n_conf, system.dof);
    observation.E.resize(n_conf, 1);
    observation.G.resize(n_conf, system.dof);
    for (Eigen::Index conf = 0; conf < n_conf; ++conf) {
        observation.R.row(conf) = base;
        for (Eigen::Index atom = 0; atom < n_atoms; ++atom) {
            for (Eigen::Index axis = 0; axis < 3; ++axis) {
                const double shift =
                    0.04 * std::sin(0.7 * static_cast<double>(conf + 1) +
                                    0.15 * static_cast<double>(atom) +
                                    0.4 * static_cast<double>(axis));
                observation.R(conf, 3 * atom + axis) += shift;
            }
        }
        double energy = 0.0;
        for (Eigen::Index coord = 0; coord < system.dof; ++coord) {
            const double value = observation.R(conf, coord);
            energy += 0.01 * value * value;
            observation.G(conf, coord) = 0.02 * value;
        }
        observation.E(conf, 0) = energy;
    }
    aux::AuxiliaryFunctionality auxiliary;
    auxiliary.assembleMatrixOfRepetitiveCoordinates(observation.R, system.x,
                                                    system.indices);
    auxiliary.assembleVectorFromEnergyAndGradient(observation, system.y);
    return system;
}

/// Exact NLML on the Cholesky factor. Pair tiles and directional tiles are
/// selected independently so the channel-pair fallback stays reachable.
inline void prepareExactPeriodicModel(GaussianProcessRegression& model,
                                      const SyntheticPeriodicDerivative& system,
                                      bool pair_tiles, bool directional_tiles)
{
    InputParameters parameters;
    model.initialize(parameters, system.configuration);
    model.setHssvdBackend(false);
    model.setHssvdObjectiveContractions(false);
    model.setHyperparameterObjectiveMode(HyperparameterObjectiveMode::NLML);
    model.setPairLocalTiles(pair_tiles);
    model.setPairLocalDirectionalTiles(directional_tiles);
    model.setPrincipledNugget(false);
    auto& kernel = model.getSexpAtCovarianceFunction();
    kernel.setMagnSigma2(1.0);
    kernel.getLengthScaleRef().resize(1, system.configuration.n_pt);
    kernel.getLengthScaleRef().setConstant(1.0);
    kernel.setLengthScale(1.0);
    model.getLikGaussian().setSigma2(1.0e-5);
    model.getConstantCovarianceFunction().setConstSigma2(0.0);
}

inline Eigen::VectorXd syntheticTheta(GaussianProcessRegression& model)
{
    return model.getSexpAtCovarianceFunction().combineParameters();
}

inline double relativeMaxAbs(double actual, double expected)
{
    const double scale = std::max(1.0, std::abs(expected));
    return std::abs(actual - expected) / scale;
}

inline double relativeMaxAbs(const Eigen::VectorXd& actual,
                             const Eigen::VectorXd& expected)
{
    if (actual.size() != expected.size() || expected.size() == 0)
        return std::numeric_limits<double>::infinity();
    const double scale = std::max(1.0, expected.cwiseAbs().maxCoeff());
    return (actual - expected).cwiseAbs().maxCoeff() / scale;
}

}  // namespace tests
}  // namespace gpr

#endif  // GPR_TESTS_SUPPORT_SYNTHETIC_PERIODIC_DERIVATIVE_H_
