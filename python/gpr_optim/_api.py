# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Core convenience functions for running GPR dimer searches."""

import os
import sys

import numpy as np

from gpr_optim._core import (
    AtomicDimer,
    DistanceMetricType,
    PotentialWrapper,
    canonical_dimer_parameters,
)


class _ParameterDict(dict):
    def __eq__(self, other):
        if not isinstance(other, dict):
            return NotImplemented
        if self.keys() != other.keys():
            return False
        for key, value in self.items():
            other_value = other[key]
            if isinstance(value, np.ndarray) or isinstance(other_value, np.ndarray):
                if not np.array_equal(np.asarray(value), np.asarray(other_value)):
                    return False
            elif value != other_value:
                return False
        return True

    def __ne__(self, other):
        equal = self.__eq__(other)
        if equal is NotImplemented:
            return NotImplemented
        return not equal


def default_parameters():
    """Return a dict of all InputParameters, dimer settings included.

    The dimer keys (separation, rotation and translation methods,
    tolerances, phase limits) carry the values ``gprd`` runs with, from
    :func:`gpr_optim._core.canonical_dimer_parameters`. ``prior_mu``,
    ``prior_nu``, and ``prior_s2`` default to the published Student-t values
    (0, 20, and 1), both in the literal dict and in that update. Zero is not
    a sentinel: the densities divide by ``prior_nu`` and ``prior_s2``.
    ``initialize()`` copies this initial triple onto the Student-t magnitude,
    Gaussian length-scale, and log-normal priors; during data-bearing
    hyperparameter fitting, ``setHyperparameters()`` overwrites Student-t
    ``s2`` with ``target_variance`` and Gaussian ``s2`` with
    ``seed_length_scale_**2`` so the scales do not remain shared.
    The remaining keys are neutral placeholders that a search fills in
    (coordinates, cell, GP hyperparameters). Modify the returned dict and
    pass it to :func:`run_dimer`.

    The keys correspond directly to the ``InputParameters`` struct fields
    in the C++ code.  Array-valued parameters (``R_init``, ``G_init``,
    ``orient_init``, ``param_trans``, ``dist_sp``, ``cell_dimensions``)
    must be numpy arrays of the correct size.

    Returns
    -------
    params : dict
        A dictionary with all default parameter values.
    """
    params = _ParameterDict(
        {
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
            "cell_periodic": np.ones(3, dtype=np.int32),
            "gp_sigma2": 1e-4,
            "jitter_sigma2": 1e-4,
            "optimization_alg": "SCG_opt",
            "sigma2": 1e-4,
            "magnSigma2": 0.0,
            "constSigma2": 0.0,
            "use_alpha_k_predict_mean": True,
            "use_alpha_k_laplace_mean": True,
            "laplace_skip_scg_threshold": 0.0,
            "use_training_geometry_handle": True,
            "use_rigid_null_deflation": False,
            "profile_predict_mean": False,
            "profile_energy_split": False,
            "profile_gradient_split": False,
            "profile_dimer_times": False,
            "log_training_geometry": False,
            "log_rank_block_cholesky": False,
            "scalapack_block_size": 0,
            "scalapack_nprow": 0,
            "cutlass_plugin_path": "",
            "prior_mu": 0.0,
            "prior_nu": 20.0,
            "prior_s2": 1.0,
            "es_dist_metric": DistanceMetricType.EMD,
            "es_threshold": 1.2,
            "es_use_adaptive_threshold": False,
            "es_adaptive_A": 1.3,
            "es_adaptive_floor": 0.25,
            "es_t_min": 0.15,
            "es_delta_explore": 0.35,
            "es_half_life": 50,
            "fps_metric": DistanceMetricType.EMD,
            "fps_history": 5,
            "rotation_removal_projection_threshold": float("inf"),
            "rot_opt": "lbfgs",
            "check_derivative": "false",
            "report_level": 1,
            "max_iter": 400,
            "tolerance_func": 1e-3,
            "tolerance_sol": 1e-3,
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
    )
    # A dict of zeros defines no dimer: the images coincide at zero separation.
    params.update(canonical_dimer_parameters(1))
    return params


def preset_parameters(name="default"):
    """Return a parameter dict with preset values for common use cases.

    Presets override specific keys of :func:`default_parameters`:

    - ``"default"`` -- same as :func:`default_parameters`
    - ``"fast"`` -- fewer iterations, looser convergence
    - ``"accurate"`` -- more iterations, tighter convergence

    Parameters
    ----------
    name : str
        Preset name.

    Returns
    -------
    params : dict
    """
    params = default_parameters()
    if name == "default":
        pass
    elif name == "fast":
        params.update(
            T_dimer=0.1,
            num_bigiter=3,
            num_iter=50,
            max_iter=100,
            tolerance_func=1e-3,
            tolerance_sol=1e-3,
            report_level=0,
        )
    elif name == "accurate":
        params.update(
            T_dimer=0.001,
            num_bigiter=20,
            num_iter=200,
            max_iter=800,
            tolerance_func=1e-6,
            tolerance_sol=1e-6,
        )
    else:
        raise ValueError(
            f"Unknown preset: {name!r}. Use 'default', 'fast', or 'accurate'."
        )
    return params


def default_gpr_parameters():
    """Return a dict of GP-relevant parameters with sensible defaults.

    This is the minimal parameter set needed to construct and train a
    :class:`GaussianProcessRegression` model without running a dimer
    search.  Modify the returned dict and pass it to
    ``GaussianProcessRegression.initialize()``.

    Returns
    -------
    params : dict
        Dictionary with GP-specific default parameter values.
    """
    return {
        "gp_sigma2": 1e-4,
        "jitter_sigma2": 1e-4,
        "sigma2": 1e-4,
        "magnSigma2": 1.0,
        "constSigma2": 0.0,
        "use_alpha_k_predict_mean": True,
        "use_alpha_k_laplace_mean": True,
        "laplace_skip_scg_threshold": 0.0,
        "use_training_geometry_handle": True,
        "use_rigid_null_deflation": False,
        "profile_predict_mean": False,
        "profile_energy_split": False,
        "profile_gradient_split": False,
        "profile_dimer_times": False,
        "log_training_geometry": False,
        "log_rank_block_cholesky": False,
        "scalapack_block_size": 0,
        "scalapack_nprow": 0,
        "cutlass_plugin_path": "",
        "prior_mu": 0.0,
        "prior_nu": 20.0,
        "prior_s2": 1.0,
        "optimization_alg": "SCG_opt",
        "max_iter": 400,
        "tolerance_func": 1e-3,
        "tolerance_sol": 1e-3,
        "lambda_limit": 1e20,
        "lambda": 10.0,
        "report_level": 0,
        "check_derivative": "false",
        "cell_dimensions": np.zeros(9),
        "actdist_fro": -1,
    }


def from_rgpot(pot):
    """Wrap an rgpot-style PES as a :class:`~gpr_optim.PotentialWrapper`.

    ``pot`` is a bound ``rgpot::PotentialBase`` or a callable matching
    rgpot ``operator()``::

        pot(positions, atomic_numbers, cell) -> (energy, forces)
        # or (energy, forces, energy_variance)
        # or (energy, forces, energy_variance, force_noise_rms)

    This is the Python hook for ``PotentialWrapper::from_rgpot``. C++
    callers use the templated ``from_rgpot(RgPot&)`` /
    ``from_rgpot(shared_ptr<RgPot>)`` overloads or the C++-only
    ``from_rgpot(shared_ptr<rgpot::PotentialBase>)``. rgpot does not
    publish nanobind types; a real C++ pot is held through that base.
    The returned wrapper is the same type-erased PES the CLI attaches.

    Parameters
    ----------
    pot : object or callable
        Bound C++ PotentialBase, or an rgpot-style callable.

    Returns
    -------
    PotentialWrapper
    """
    return PotentialWrapper.from_rgpot(pot)


def _append_observations(base, extra):
    """Stack two Observation rows. An empty side leaves the other unchanged."""
    if extra is None:
        return base
    extra_R = np.asarray(extra.R)
    if extra_R.size == 0 or extra_R.shape[0] == 0:
        return base
    base_R = np.asarray(base.R) if base is not None else np.zeros((0, 0))
    if base is None or base_R.size == 0 or base_R.shape[0] == 0:
        return extra
    from gpr_optim._core import Observation

    stacked = Observation()
    stacked.R = np.vstack([base_R, extra_R])
    stacked.E = np.vstack(
        [
            np.asarray(base.E).reshape(-1, 1),
            np.asarray(extra.E).reshape(-1, 1),
        ]
    )
    stacked.G = np.vstack([np.asarray(base.G), np.asarray(extra.G)])
    return stacked


def _file_path(value):
    """A filesystem path, or None when value is not one."""
    if isinstance(value, (str, os.PathLike)):
        return os.fspath(value)
    return None


def _seed_observations(initial_obs, gp, init_data):
    """Observations from an explicit table, a file, or a fitted GP."""
    rows = initial_obs
    if isinstance(init_data, (str, os.PathLike)):
        from gpr_optim._core import load_gp_observations

        rows = _append_observations(rows, load_gp_observations(os.fspath(init_data)))
    elif init_data is not None and hasattr(init_data, "R"):
        rows = _append_observations(rows, init_data)
    path = _file_path(gp)
    if path is not None:
        from gpr_optim._core import load_gp_observations

        rows = _append_observations(rows, load_gp_observations(path))
    elif gp is not None and hasattr(gp, "to_observation"):
        if getattr(gp, "n_observations", 0) > 0:
            rows = _append_observations(rows, gp.to_observation())
    elif gp is not None:
        raise TypeError(
            "gp must be a GaussianProcess or a path to gp-state.npz, "
            f"not {type(gp).__name__}"
        )
    return rows


def install_dimer_kernel(dimer, gp, init_data=None):
    """Install a saved kernel onto a dimer that has already been initialized.

    A path loads that file. A fitted GaussianProcess is written and then
    loaded, so its hyperparameters move with its rows. An unfitted model
    with no path leaves the dimer's own kernel in place and does not ask
    the dimer for a model. A file whose kernel describes a different
    search leaves that kernel in place too: the seed rows were already
    given to the dimer, which is how the command-line search treats the
    same file.
    """
    path = _file_path(gp)
    fitted = gp is not None and getattr(gp, "_is_fit", False) and hasattr(gp, "save")
    temporary = None
    if path is None and fitted:
        import tempfile

        handle = tempfile.NamedTemporaryFile(
            prefix="gp-state-", suffix=".npz", delete=False
        )
        handle.close()
        temporary = handle.name
        gp.save(temporary)
        path = temporary
    if path is None:
        path = _file_path(init_data)
    if path is None:
        return
    try:
        model = dimer.get_gpr_model()
        if model is None:
            return
        from gpr_optim._core import apply_saved_gp_state
        from gpr_optim.errors import InternalError

        try:
            apply_saved_gp_state(model, path)
        except InternalError as error:
            # The same words the gpr binary prints. The rows are already
            # on the dimer; only a matching kernel is preserved.
            if (
                str(error) != "saved GP kernel does not match this search; seed "
                "observations were loaded"
            ):
                raise
            print(str(error), file=sys.stderr)
        else:
            dimer.preserve_seed_kernel()
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass


def run_dimer(
    params,
    initial_obs,
    mid_point_obs,
    orientation,
    atoms_config,
    potential_fn,
    *,
    gp=None,
    init_data=None,
):
    """Run an atomic dimer saddle point search.

    This is a convenience wrapper that creates the C++ objects and
    executes the GPR dimer algorithm in a single call.

    Parameters
    ----------
    params : dict
        Parameter dictionary.  Start from :func:`default_parameters`
        (which carries the settings ``gprd`` runs with) and override the
        keys you need.  The keys that matter most are:

        - ``dimer_sep`` -- dimer separation distance
        - ``T_dimer`` -- force convergence threshold
        - ``num_bigiter`` -- max outer iterations
        - ``num_iter`` -- max inner iterations
        - ``method_rot`` -- rotation method (``"LBFGS_alg"``)
        - ``method_trans`` -- translation method (``"LBFGS_alg"``)
        - ``param_trans`` -- ``[step_length, max_step_length]``
        - ``cell_dimensions`` -- 3x3 cell as flat 9-element array
        - ``cell_periodic`` -- periodic axes a, b, c as three ints; the
          minimum image acts along the periodic ones only

    initial_obs : Observation
        Initial observation data.  Set ``R`` to the initial coordinates
        (shape ``(N_obs, 3*N_atoms)``), ``E`` to energies (shape
        ``(N_obs, 1)``), and ``G`` to gradients (shape
        ``(N_obs, 3*N_atoms)``).
    mid_point_obs : Observation
        Observation at the dimer mid-point (same field layout as
        *initial_obs* but with a single row).
    orientation : numpy.ndarray
        Initial dimer orientation, shape ``(1, 3*N_moving)``.
    atoms_config : AtomsConfiguration
        Atomic configuration.  Set ``positions`` (shape
        ``(1, 3*N_atoms)``), ``is_frozen`` (shape ``(1, N_atoms)``,
        dtype uint8), ``id`` (shape ``(1, N_atoms)``, dtype uint32),
        and ``atomic_nrs`` (shape ``(1, N_atoms)``, dtype int32).
    potential_fn : callable or PotentialWrapper
        An EON-style callback ``fn(positions, atomic_numbers, forces,
        box) -> energy``, or a :class:`~gpr_optim.PotentialWrapper`
        (including one from :func:`from_rgpot`).

    Returns
    -------
    dimer : AtomicDimer
        The dimer object after the search. Check ``get_converged()`` and
        ``get_termination_reason()`` before you use the geometry. Retrieve
        results with:

        - ``dimer.get_final_energy()``
        - ``dimer.get_final_coord_of_mid_point()``
        - ``dimer.get_final_gradient_at_mid_point()``
        - ``dimer.get_final_curvature()``
        - ``dimer.get_total_force_calls()``
        - ``dimer.get_iterations()``
    """
    pot = (
        potential_fn
        if isinstance(potential_fn, PotentialWrapper)
        else PotentialWrapper(potential_fn)
    )
    initial_obs = _seed_observations(initial_obs, gp, init_data)
    dimer = AtomicDimer()
    dimer.initialize(params, initial_obs, mid_point_obs, orientation, atoms_config)
    install_dimer_kernel(dimer, gp, init_data)
    dimer.execute(pot)
    return dimer
