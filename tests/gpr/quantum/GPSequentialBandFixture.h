// SPDX-License-Identifier: MIT
#pragma once
#include <iostream>

#include "gpr/quantum/GPLineIntegralNEB.h"
#include "gpr/quantum/GaussianFunctionalDesign.h"
namespace sequentialbandtest {
using namespace gpr::quantum;
using namespace gpr::quantum::functionaldesign;
inline void require(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}
inline Vector geometry(double r)
{
    Vector x = Vector::Zero(6);
    x[0] = -.5 * r;
    x[3] = .5 * r;
    return x;
}
inline PotentialEvaluation measured(double r, const MassMetric& metric)
{
    const double d = r - 1.15;
    PotentialEvaluation value;
    value.energy = .4 * d * d + .025 * d * d * d + .07 * d * d * d * d;
    Vector gradient = Vector::Zero(6);
    gradient[3] = .8 * d + .075 * d * d + .28 * d * d * d;
    gradient[0] = -gradient[3];
    value.gradient = metric.gradient(gradient);
    return value;
}
inline gpr::AtomsConfiguration configuration()
{
    gpr::AtomsConfiguration c;
    c.atoms_mov.type.resize(1, 2);
    c.atoms_mov.type.setZero();
    c.atoms_froz_active.positions.resize(1, 0);
    c.atoms_froz_active.type.resize(1, 0);
    c.pairtype.resize(1, 1);
    c.pairtype.setZero();
    c.n_pt = 1;
    for (auto& entry: c.cell)
        entry = 0;
    return c;
}
inline gpr::InputParameters parameters()
{
    gpr::InputParameters p;
    p.sigma2.value = 1e-5;
    p.jitter_sigma2.value = 1e-5;
    p.magnSigma2.value = 1;
    p.max_iter.value = 3;
    p.report_level.value = 0;
    p.optimization_alg.value = "SCG_opt";
    return p;
}
inline Vector channels(const std::vector<PotentialEvaluation>& values)
{
    Vector result(7 * values.size());
    const Eigen::Index n = values.size();
    for (Eigen::Index j = 0; j < n; ++j) {
        result[j] = values[j].energy;
        for (Eigen::Index k = 0; k < 6; ++k)
            result[n * (k + 1) + j] = values[j].gradient[k];
    }
    return result;
}
}  // namespace sequentialbandtest
