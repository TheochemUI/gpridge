// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "gpr_optim_c.h"

#include <Eigen/Dense>
#include <cstring>

#include "../ml/GaussianProcessRegression.h"
#include "../ml/StudentTProcessRegression.h"
#include "../potentials/AnalyticalPotentials.h"
#include "../../structures/Structures.h"

// Helper: build a minimal AtomsConfiguration for n_moving atoms
static gpr::AtomsConfiguration make_config(int n_moving, int n_pairtype)
{
    gpr::AtomsConfiguration conf;
    conf.atoms_mov.type.resize(1, n_moving);
    conf.atoms_mov.type.setConstant(0);
    if (n_pairtype <= 1) {
        conf.pairtype.resize(1, 1);
        conf.pairtype(0, 0) = 0;
        conf.n_pt = 1;
    } else {
        conf.pairtype.resize(n_pairtype, n_pairtype);
        conf.pairtype.setConstant(-1);
        int pt = 0;
        for (int i = 0; i < n_pairtype; ++i) {
            for (int j = i; j < n_pairtype; ++j) {
                conf.pairtype(i, j) = pt;
                conf.pairtype(j, i) = pt;
                ++pt;
            }
        }
        conf.n_pt = pt;
    }
    return conf;
}

// Internal state stored alongside the model
struct GPRState {
    gpr::GaussianProcessRegression* model;
    gpr::AtomsConfiguration config;
    gpr::EigenMatrix R_matrix;
    Eigen::VectorXd R_indices;
    Eigen::VectorXd energy_and_gradient;
    bool trained = false;
};

struct TPState {
    gpr::StudentTProcessRegression* model;
    gpr::AtomsConfiguration config;
    bool trained = false;
};

extern "C" {

gpr_model_t gpr_create(void)
{
    auto* state = new GPRState;
    state->model = new gpr::GaussianProcessRegression;
    return static_cast<gpr_model_t>(state);
}

void gpr_destroy(gpr_model_t handle)
{
    auto* state = static_cast<GPRState*>(handle);
    delete state->model;
    delete state;
}

void gpr_initialize(gpr_model_t handle, int n_moving, int n_pairtype,
                    double jitter, int max_iter)
{
    auto* state = static_cast<GPRState*>(handle);
    state->config = make_config(n_moving, n_pairtype);

    gpr::InputParameters params;
    params.gp_sigma2.value = 1e-8;
    params.jitter_sigma2.value = jitter;
    params.sigma2.value = 1e-8;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.prior_mu.value = 0;
    params.prior_nu.value = 20;
    params.prior_s2.value = 1;
    params.optimization_alg.value = "SCG_opt";
    params.max_iter.value = max_iter;
    params.tolerance_func.value = 1e-4;
    params.tolerance_sol.value = 1e-4;
    params.report_level.value = 0;

    state->model->initialize(params, state->config);
}

void gpr_train(gpr_model_t handle, const double* R, const double* E,
               const double* G, int n_obs, int n_coords)
{
    auto* state = static_cast<GPRState*>(handle);

    gpr::Observation obs;
    obs.R = Eigen::Map<const gpr::FieldMatrixd>(R, n_obs, n_coords);
    obs.E.resize(n_obs, 1);
    for (int i = 0; i < n_obs; ++i) obs.E(i, 0) = E[i];
    obs.G = Eigen::Map<const gpr::FieldMatrixd>(G, n_obs, n_coords);

    state->model->setHyperparameters(obs, state->config);
    state->model->optimize(obs);
    state->trained = true;
}

void gpr_predict(gpr_model_t handle, const double* R_query,
                 double* E_out, double* G_out, int n_coords)
{
    auto* state = static_cast<GPRState*>(handle);

    gpr::Observation query;
    query.R = Eigen::Map<const gpr::FieldMatrixd>(R_query, 1, n_coords);
    state->model->calculatePotential(query);

    *E_out = query.E(0, 0);
    std::memcpy(G_out, query.G.data(), n_coords * sizeof(double));
}

void gpr_predict_variance(gpr_model_t handle, const double* R_query,
                          double* var_E_out, double* var_G_out, int n_coords)
{
    auto* state = static_cast<GPRState*>(handle);

    gpr::Observation query;
    query.R = Eigen::Map<const gpr::FieldMatrixd>(R_query, 1, n_coords);
    state->model->calculateVariance(query);

    *var_E_out = query.E(0, 0);
    std::memcpy(var_G_out, query.G.data(), n_coords * sizeof(double));
}

gpr_tp_model_t gpr_tp_create(void)
{
    auto* state = new TPState;
    state->model = new gpr::StudentTProcessRegression;
    return static_cast<gpr_tp_model_t>(state);
}

void gpr_tp_destroy(gpr_tp_model_t handle)
{
    auto* state = static_cast<TPState*>(handle);
    delete state->model;
    delete state;
}

void gpr_tp_set_hyperprior(gpr_tp_model_t handle, double a, double b)
{
    auto* state = static_cast<TPState*>(handle);
    state->model->setHyperpriorParameters(a, b);
}

void gpr_lj_potential(const double* x, double* E_out, double* G_out,
                      int n_atoms, double epsilon, double sigma)
{
    std::vector<double> xv(x, x + 3 * n_atoms);
    auto [e, g] = gpr::potentials::lj_energy_gradient(xv, epsilon, sigma);
    *E_out = e;
    std::memcpy(G_out, g.data(), 3 * n_atoms * sizeof(double));
}

void gpr_muller_brown(const double* xy, double* E_out, double* G_out)
{
    std::vector<double> xyv(xy, xy + 2);
    auto [e, g] = gpr::potentials::muller_brown_energy_gradient(xyv);
    *E_out = e;
    G_out[0] = g[0];
    G_out[1] = g[1];
}

}  // extern "C"
