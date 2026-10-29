// SPDX-License-Identifier: MIT
#pragma once
#include "gpr/quantum/ConstrainedImaginaryTimePath.h"

namespace gpr::quantum::bench {

using JctcMAPSample = ConstrainedImaginaryTimeSample;
using JctcMAPTrajectory = ConstrainedImaginaryTimeTrajectory;
using JctcMAPTurningPointRefinement = IsoenergyTurningPointRefinement;
using JctcNaturalCubicPath = CartesianNaturalCubicPath;

template <class NativeEvaluate, class NativeEnergy>
inline JctcMAPTurningPointRefinement refineJctcMAPTurningPoints(
    const std::vector<Eigen::VectorXd>& cartesianPath, double contourEnergy,
    NativeEvaluate&& evaluate, NativeEnergy&& nativeEnergy,
    std::size_t maximumIterations = 32, double maximumStepBohr = .1,
    double energyTolerance = 1e-12)
{
    return refineIsoenergyTurningPoints(
        cartesianPath, contourEnergy, std::forward<NativeEvaluate>(evaluate),
        std::forward<NativeEnergy>(nativeEnergy), maximumIterations,
        maximumStepBohr, energyTolerance);
}

template <class NativeEvaluate, class NativeEnergy>
inline JctcMAPTrajectory integrateJctcMAP(
    const std::vector<Eigen::VectorXd>& cartesianPath,
    const Eigen::VectorXd& masses, NativeEvaluate&& evaluate,
    NativeEnergy&& nativeEnergy, double timeStep = 4.,
    double boltzmann = 3.1668152e-6, std::size_t maximumSteps = 1000000,
    double endTolerance = 1e-3)
{
    return integrateConstrainedImaginaryTimePath(
        cartesianPath, masses, std::forward<NativeEvaluate>(evaluate),
        std::forward<NativeEnergy>(nativeEnergy), timeStep, boltzmann,
        maximumSteps, endTolerance);
}

inline std::vector<Eigen::VectorXd> sampleJctcBondCenteredRing(
    const JctcMAPTrajectory& trajectory, std::size_t fullBeads)
{
    return sampleBondCenteredImaginaryTimeRing(trajectory, fullBeads);
}

}  // namespace gpr::quantum::bench
