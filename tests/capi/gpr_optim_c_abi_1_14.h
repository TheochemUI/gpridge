/* Frozen ABI 1.14 declarations used to compile the old-caller regression. */
#ifndef GPR_OPTIM_C_ABI_1_14_H
#define GPR_OPTIM_C_ABI_1_14_H

#include <stddef.h>

#define GPR_C_ABI_MAJOR 1
#define GPR_C_ABI_MINOR 14
#define GPR_SUCCESS 0
#define GPR_NEB_STANDARD 0

typedef int gpr_neb_mode_t;
typedef int gpr_acquisition_t;
typedef int gpr_uncertainty_mode_t;
typedef int gpr_hyperparameter_mode_t;
typedef int gpr_hyperparameter_objective_t;
typedef int gpr_distance_metric_t;

typedef struct {
    gpr_neb_mode_t mode;
    double conv_tol;
    int max_outer_iter;
    int max_inner_iter;
    double inner_step_size;
    double spring_constant;
    int climbing_image;
    double ci_activation_tol;
    int n_atoms;
    int use_idpp;
    gpr_acquisition_t acquisition;
    double ucb_kappa;
    int evals_per_iter;
    int use_triplet;
    unsigned int seed;
    int verbose;
    gpr_uncertainty_mode_t uncertainty_mode;
    int use_psis_laplace;
    int use_psis_deterministic;
    int use_delta_method;
    int use_zbl_prior_mean;
    int rff_features;
    gpr_hyperparameter_mode_t hyperparameter_mode;
    gpr_hyperparameter_objective_t hyperparameter_objective;
    int max_inner_iter_gp;
    double inner_conv_tol;
    gpr_distance_metric_t trust_metric;
    int use_adaptive_trust;
    double trust_radius;
    double trust_adaptive_A;
    double trust_adaptive_floor;
    double trust_t_min;
    double trust_delta_explore;
    int trust_half_life;
    double trust_ratio_at_limit;
    int scalapack_block_size;
    int scalapack_nprow;
    double lbfgs_max_move;
    int lbfgs_memory;
    double lbfgs_inverse_curvature;
    double lbfgs_finite_difference;
    int lbfgs_auto_scale;
    int lbfgs_angle_reset;
    int lbfgs_distance_reset;
    int reparam_period;
    double reparam_tol;
    int use_ff_prior_mean;
} gpr_neb_config_t;

typedef struct gpr_neb_s* gpr_neb_t;
typedef void (*gpr_oracle_fn)(int, const double*, double*, double*, void*);

gpr_neb_config_t gpr_neb_config_defaults(void);
gpr_neb_t gpr_neb_search(gpr_oracle_fn, void*, const double*, const double*,
                         int, int, const gpr_neb_config_t*);
int gpr_neb_result_image_positions(gpr_neb_t, int, double*, int);
void gpr_neb_result_destroy(gpr_neb_t);
int gpr_last_status(void);
const char* gpr_last_error_message(void);

#endif
