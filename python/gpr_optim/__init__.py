from gpr_optim._core import (
    AtomicDimer,
    AtomsConfiguration,
    DebugLevels,
    DistanceMetricType,
    FrozenAndMovingAtoms,
    Observation,
    OptimizationAlgorithms,
    PotentialWrapper,
    _make_input_parameters,
)

__all__ = [
    "AtomicDimer",
    "AtomsConfiguration",
    "DebugLevels",
    "DistanceMetricType",
    "FrozenAndMovingAtoms",
    "Observation",
    "OptimizationAlgorithms",
    "PotentialWrapper",
    "default_parameters",
    "run_dimer",
]


def default_parameters():
    """Return a dict of all InputParameters defaults.

    Users can modify the returned dict and pass it to ``run_dimer()`` or
    ``_make_input_parameters()``.
    """
    import numpy as np

    return {
        "i_dist": 0,
        "i_run": 0,
        "dist_sp": np.zeros(4),
        "actdist_fro": 5,
        "R_init": np.zeros(3),
        "E_init": 0.0,
        "G_init": np.zeros(3),
        "orient_init": np.zeros(3),
        "dimer_sep": 0.0,
        "method_rot": "none",
        "method_trans": "none",
        "param_trans": np.zeros(2),
        "eval_image1": 0,
        "T_dimer": 0.0,
        "initrot_nogp": 0,
        "T_anglerot_init": 0.0,
        "num_iter_initrot": 0,
        "T_anglerot_gp": 0.0,
        "num_iter_rot_gp": 0,
        "divisor_T_dimer_gp": 0,
        "disp_max": 0.0,
        "ratio_at_limit": 0.0,
        "num_bigiter_initloc": 0,
        "num_bigiter_initparam": 0,
        "num_bigiter": 0,
        "num_iter": 0,
        "islarge_num_iter": 0,
        "load_file": "none",
        "save_file": "none",
        "use_prune": False,
        "start_prune_at": 10,
        "nprune_vals": 3,
        "prune_threshold": 0.5,
        "debug_output_dir": "output",
        "debug_output_file_R": "position",
        "debug_output_file_E": "energy",
        "debug_output_file_G": "gradient",
        "debug_output_file_extension": "dat",
        "debug_offset_from_mid_point": 3.0,
        "debug_dy": 0.1,
        "debug_dz": 0.1,
        "debug_level": 0,
        "pot_general": "none",
        "cell_dimensions": np.zeros(9),
        "gp_sigma2": 0.0,
        "jitter_sigma2": 0.0,
        "optimization_alg": "SCG_opt",
        "sigma2": 0.0,
        "magnSigma2": 0.0,
        "constSigma2": 0.0,
        "prior_mu": 0.0,
        "prior_nu": 0.0,
        "prior_s2": 0.0,
        "es_dist_metric": DistanceMetricType.EMD,
        "es_threshold": 1.2,
        "fps_metric": DistanceMetricType.EMD,
        "fps_history": 5,
        "rotation_removal_projection_threshold": float("inf"),
        "rot_opt": "lbfgs",
        "check_derivative": "false",
        "report_level": 1,
        "max_iter": 400,
        "tolerance_func": 1e-4,
        "tolerance_sol": 1e-4,
        "lambda_limit": 1e20,
        "lambda": 10.0,
        "learning_rate": 0.8,
        "learning_rate_decay": 0.999,
        "beta1": 0.9,
        "beta2": 0.99,
        "epsilon": 1e-8,
        "weight_decay": 0.0,
        "amsgrad": True,
    }


def run_dimer(
    params, initial_obs, mid_point_obs, orientation, atoms_config, potential_fn
):
    """Run an atomic dimer saddle point search.

    Parameters
    ----------
    params : dict
        Parameter dict (see ``default_parameters()``).
    initial_obs : Observation
        Initial observation data (R, E, G).
    mid_point_obs : Observation
        Observation at the dimer mid-point.
    orientation : numpy.ndarray
        Initial dimer orientation, shape ``(1, 3*N_moving)`` (flat row).
    atoms_config : AtomsConfiguration
        Atomic configuration with positions, frozen flags, etc.
    potential_fn : callable
        ``fn(positions, atomic_numbers, forces, box) -> energy``.

    Returns
    -------
    dimer : AtomicDimer
        The converged dimer object. Query results via its getter methods.
    """
    inp = _make_input_parameters(params)
    pot = PotentialWrapper(potential_fn)
    dimer = AtomicDimer()
    dimer.initialize(inp, initial_obs, mid_point_obs, orientation, atoms_config)
    dimer.execute(pot)
    return dimer
