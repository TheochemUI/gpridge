// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#ifndef GPR_TESTS_MULLER_BROWN_BAND_H_
#define GPR_TESTS_MULLER_BROWN_BAND_H_

#include <functional>
#include <utility>
#include <vector>

#include "gpr/neb/GPNEB.h"
#include "gpr/potentials/AnalyticalPotentials.h"

namespace gpr::test_helpers {

inline std::pair<double, Eigen::VectorXd> mb_oracle(const Eigen::VectorXd& x)
{
    std::vector<double> xy = {x(0), x(1)};
    auto [e, g] = potentials::muller_brown_energy_gradient(xy);
    return {e, Eigen::Map<Eigen::VectorXd>(g.data(), 2)};
}

inline gpr::neb::GPNEBResult mullerBrownBand(
    gpr::neb::NEBMode mode, bool sweep, bool verbose = false,
    const std::function<void(const std::vector<Eigen::VectorXd>&,
                             const std::vector<Eigen::VectorXd>&)>& probe = {},
    gpr::neb::NEBOracle oracle = mb_oracle)
{
    Eigen::VectorXd min1(2), min2(2);
    min1 << gpr::potentials::MULLER_BROWN_MINIMA[0][0],
        gpr::potentials::MULLER_BROWN_MINIMA[0][1];
    min2 << gpr::potentials::MULLER_BROWN_MINIMA[1][0],
        gpr::potentials::MULLER_BROWN_MINIMA[1][1];
    gpr::neb::GPNEBConfig config;
    config.gp_local_row_probe = probe;
    config.mode = mode;
    config.max_outer_iter = 400;
    config.conv_tol = 0.5;
    config.spring_constant = 1.0;
    config.lbfgs_max_move = 0.1;
    config.climbing_image = true;
    config.climbing_image_converged_only = false;
    config.gp_local_sweep = sweep;
    config.gp_local_trust = 0.1;
    config.verbose = verbose;
    return gpr::neb::gpNEB(std::move(oracle), min1, min2, 7, config);
}

}  // namespace gpr::test_helpers

#endif
