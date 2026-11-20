# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""GPDimer driver: atoms + oracle + a GP.

Mirror of GPNEB but for single-saddle search via the dimer method.
The GP is supplied (not owned) so the same instance can flow from
GPNEB through GPDimer for warm-started refinement -- the GP carries
the accumulated training set + fitted theta + layered-chain config.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any, Optional

import numpy as np

from gpr_optim._observers import ObservableDriver
from gpr_optim.baker_board import (
    resolve_model_profile,
)


_FORCE_NORMS = ("l2", "linf", "max_force_on_atom")


def _resolve_force_norm(norm: Any) -> Optional[int]:
    """The ``ConvergenceNorm`` integer for a name, enum member or integer.

    ``None`` stays ``None``, which leaves the dimer on its default L2 norm.
    """
    if norm is None:
        return None
    if isinstance(norm, str):
        name = norm.strip().lower()
        if name not in _FORCE_NORMS:
            raise ValueError(
                f"convergence_force_norm must be one of {', '.join(_FORCE_NORMS)}; "
                f"got {norm!r}"
            )
        return _FORCE_NORMS.index(name)
    value = int(norm)
    if not 0 <= value < len(_FORCE_NORMS):
        raise ValueError(
            f"convergence_force_norm must be a ConvergenceNorm value; got {norm!r}"
        )
    return value


def _frozen_indices(atoms) -> list[int]:
    """Indices ASE fixes with :class:`ase.constraints.FixAtoms`.

    Any other constraint is refused: the dimer can freeze whole atoms and
    nothing narrower, and silently moving atoms the caller constrained is
    worse than an error.
    """
    from ase.constraints import FixAtoms

    frozen: set[int] = set()
    for constraint in atoms.constraints:
        if not isinstance(constraint, FixAtoms):
            raise ValueError(
                f"GPDimer cannot honour the constraint {type(constraint).__name__}; "
                "only ase.constraints.FixAtoms is supported"
            )
        frozen.update(int(i) for i in constraint.index)
    if len(frozen) >= len(atoms):
        raise ValueError("GPDimer needs at least one atom that is not fixed")
    return sorted(frozen)


class GPDimer(ObservableDriver):
    """GP-accelerated dimer search for a first-order saddle point.

    The search runs in C++ (``AtomicDimer``) on the Gaussian-process
    surrogate held by ``gp``. The ``oracle`` calculator is called only to
    measure the true energy and forces, and :attr:`oracle_calls` counts those
    calls. The constructor copies ``atoms``; the result is in :attr:`atoms`
    after :meth:`run`.

    Parameters
    ----------
    atoms : ase.Atoms
        Start geometry. A cold start can be any structure near the saddle
        point. A warm start from a GP-NEB run passes the climbing image.
        Only :class:`ase.constraints.FixAtoms` is supported: any other
        constraint raises ``ValueError``, and so does a start in which every
        atom is fixed. Fixed atoms keep their input coordinates exactly.
    oracle : ase.calculators.calculator.Calculator
        Provider of the true energy (eV) and forces (eV/Angstrom).
    gp : gpr_optim.gp.GaussianProcess
        Shared surrogate. If it is already fit (for example after a GPNEB
        run), the dimer skips the cold-start fit and starts from its
        observations and hyperparameters.
    orient : numpy.ndarray, optional
        Initial dimer orientation, shape ``(n_atoms, 3)``. Rows of fixed
        atoms are ignored. The default is a random direction over the moving
        atoms, drawn from ``seed`` and scaled to norm 0.01.
    seed : int, default 42
        Seed of the random generator that draws the default orientation.
    verbose : bool, default True
        Selects the C++ report level, 1 for ``True`` and 0 for ``False``. The
        report goes to standard error, and level 0 writes none of it. The
        one-shot diagnostics that the library prints with ``fprintf`` (the
        ``[hssvd]`` conditioning line) are not part of that report.
    parameters : mapping, optional
        Entries of ``default_parameters()`` that replace the dimer settings
        (for example ``{"gp_sigma2": 1e-4}``). The ``fmax`` and ``steps`` of
        :meth:`run` and ``convergence_force_norm``, when given, replace the
        entries in turn. Unknown names raise when the search starts.
        :attr:`parameters_used` lists what the last run used.
    convergence_force_norm : {"l2", "linf", "max_force_on_atom"}, optional
        Norm of the midpoint force that ``fmax`` is compared with. The
        default ``None`` keeps the L2 norm of the whole force vector.
        ``"linf"`` is the largest absolute component and
        ``"max_force_on_atom"`` the largest per-atom force magnitude. A
        :class:`~gpr_optim._core.ConvergenceNorm` member is accepted too.
    model_profile : str or GPModelProfile or None
        Forwarded to the dimer's GP with ``set_model_profile``. The default
        ``None`` keeps the library profile. ``"gprd_zbl"`` is the profile
        the Baker-24 board runs use.
    logfile : str, os.PathLike, file-like or None
        One line per oracle call, as an ASE optimizer logs its steps. A
        string or path-like object is a file name and ``"-"`` is standard
        output. An object with ``write`` is used as is.
    trajectory : str, os.PathLike, file-like or None
        A file name opens a readcon trajectory that receives every
        oracle-evaluated geometry with its energy and forces, which needs
        the ``readcon`` package. An object with a ``write`` method may be
        passed instead.

    Notes
    -----
    Energies inside the search are measured from the energy at the first
    oracle call, which is the start geometry. :attr:`energy_eV` is therefore
    relative to that level, not an absolute energy.

    :meth:`~gpr_optim._observers.ObservableDriver.attach` registers
    observers that run every ``interval`` oracle calls. The dimer loop runs
    in C++, so an oracle evaluation is the step unit; see
    :mod:`gpr_optim._observers`.
    """

    def __init__(
        self,
        atoms,
        *,
        oracle,
        gp,
        orient: Optional[np.ndarray] = None,
        seed: int = 42,
        verbose: bool = True,
        model_profile: Any = None,
        logfile: Any = None,
        trajectory: Any = None,
        convergence_force_norm: Any = None,
        parameters: Optional[Mapping[str, Any]] = None,
    ):
        self.atoms = atoms.copy()
        """Working copy of the start geometry. After :meth:`run` it holds the
        final midpoint geometry, without a calculator."""
        self.oracle = oracle
        """The calculator that measures the true energy and forces."""
        self.gp = gp
        """The shared :class:`~gpr_optim.gp.GaussianProcess`. :meth:`run`
        adds the oracle observations to it and refits it."""
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.model_profile = model_profile
        self.convergence_force_norm = _resolve_force_norm(convergence_force_norm)
        self.parameters = dict(parameters) if parameters else {}
        self.parameters_used: dict = {}

        n_atoms = len(self.atoms)
        frozen = _frozen_indices(self.atoms)
        self._moving = np.setdiff1d(np.arange(n_atoms), frozen).astype(int)
        n_moving = len(self._moving)
        if orient is None:
            rng = np.random.default_rng(self.seed)
            v = np.zeros((n_atoms, 3))
            w = rng.standard_normal((n_moving, 3))
            v[self._moving] = w / np.linalg.norm(w) * 0.01  # gprd's --magnitude
        else:
            v = np.asarray(orient, dtype=np.float64).reshape(n_atoms, 3)
        self.orient = v
        """Initial orientation, shape ``(n_atoms, 3)``."""

        self.converged = False
        """True when the true force at the final midpoint met ``fmax`` and
        the index stencil measured there found exactly one negative mode. A
        force stop the stencil does not certify reports False with
        :attr:`termination_reason` ``"uncertified_force_stop"``."""
        self.certified = False
        """True when the index stencil at the force stop certified one
        negative mode."""
        self.n_certificate_calls = 0
        """True potential evaluations spent by the force-stop index stencil."""
        self.oracle_calls = 0
        """Evaluations of the true potential made by :meth:`run`. The
        surrogate is not counted."""
        self.outer_iterations = 0
        """Outer relaxation phases that :meth:`run` completed."""
        self.energy_eV = float("nan")
        """Energy of the final midpoint in eV, relative to the energy at the
        first oracle call. ``nan`` until :meth:`run` has finished."""
        self.elapsed_s = float("nan")
        """Wall-clock time of the C++ search in seconds. ``nan`` until
        :meth:`run` has finished."""
        self.energy_zero_level = float("nan")
        """Energy at the first oracle call in eV, the zero of :attr:`energy_eV`.
        ``energy_eV + energy_zero_level`` is the absolute energy of the
        final midpoint. ``nan`` until :meth:`run` has finished."""
        self.forces = np.zeros((n_atoms, 3))
        """Forces at the final midpoint in eV/Angstrom, shape ``(n_atoms, 3)``
        and zero on fixed atoms. Zeros until :meth:`run` has finished."""
        self.curvature = float("nan")
        """Curvature along the final dimer orientation in eV/Angstrom^2.
        ``nan`` until :meth:`run` has finished, and when the search stopped
        on the starting forces before the first rotation."""
        self.final_orient = np.zeros((n_atoms, 3))
        """Orientation of the dimer when the search stopped, shape
        ``(n_atoms, 3)`` with zero rows on fixed atoms. It is :attr:`orient`
        when the search stopped before the first rotation. Zeros until
        :meth:`run` has finished."""
        self.termination_reason = "not_run"
        """Why the last search stopped, as a short name such as
        ``"force_converged"``, ``"iteration_budget"`` or ``"oracle_budget"``.
        ``"not_run"`` before :meth:`run`."""
        self._init_observers("GPDimer", logfile, trajectory)

    @property
    def warm_started(self) -> bool:
        """True when the GP is fitted at the time of the call.

        A GP that a :class:`~gpr_optim.neb.GPNEB` run has fitted gives True
        before :meth:`run`. Read it before the search: :meth:`run` fits the
        GP, so the value is True afterwards for every GP.
        """
        return bool(self.gp.is_fit)

    def _make_force_callback(self):
        from gpr_optim.ase_bridge import dimer_force_fn_from_calculator

        return dimer_force_fn_from_calculator(
            self.atoms, self.oracle, gp=self.gp, observers=self.observers
        )

    def run(
        self,
        fmax: Optional[float] = None,
        steps: Optional[int] = None,
        max_oracle_calls: Optional[int] = None,
        max_wall_seconds: Optional[float] = None,
    ) -> bool:
        """Run the dimer search until it converges or a limit is reached.

        The driver invokes the C++ ``AtomicDimer`` through the nanobind
        binding, seeds it with the observations of the shared GP, and applies
        the GP's layered-chain configuration to the dimer's internal model.
        After the search it writes the final midpoint into :attr:`atoms`,
        fills the result attributes and refits ``gp``.

        Parameters
        ----------
        fmax : float, optional
            Force criterion in eV/Angstrom: the search stops as converged when
            the norm of the force on the dimer midpoint, the L2 norm unless
            ``convergence_force_norm`` selects another, is below it. The
            default ``None`` keeps ``T_dimer`` of the dimer parameters: the
            value in ``parameters``, else 0.1, which ``gprd`` uses too.
        steps : int, optional
            Limit on the outer relaxation phases, the alternations between the
            surrogate and the oracle. The default ``None`` keeps
            ``num_bigiter`` of the dimer parameters: the value in
            ``parameters``, else 300, as in ``gprd``.
        max_oracle_calls : int, optional
            Limit on evaluations of the true potential, the index stencil
            included. The search stops before a call that would exceed it, so
            :attr:`oracle_calls` never ends above it.

        Returns
        -------
        converged : bool
            ``True`` when the true force criterion was met and the index
            stencil at that midpoint measured one negative mode. Otherwise the
            search hit a limit or another stopping rule, and
            :attr:`termination_reason` names the cause; a zero-force point
            that is not a saddle reports ``"uncertified_force_stop"``.
        """
        from gpr_optim._core import (
            AtomicDimer,
            Observation,
            PotentialWrapper,
        )
        from gpr_optim._api import default_parameters
        from gpr_optim._adapters import ase_mic_cell
        from gpr_optim.ase_bridge import make_atoms_configuration
        from gpr_optim._core import canonical_dimer_parameters

        n_atoms = len(self.atoms)
        ase_mic_cell(self.atoms)
        params = default_parameters()
        # default_parameters() leaves the dimer separation, the rotation and
        # translation methods and every tolerance at zero; the search needs
        # the settings gprd runs with.
        params.update(canonical_dimer_parameters(1 if self.verbose else 0))
        pbc = np.asarray(getattr(self.atoms, "pbc", False), dtype=bool)
        if pbc.any():
            cell_obj = self.atoms.cell
            raw_cell = cell_obj.array if hasattr(cell_obj, "array") else cell_obj
            params["cell_dimensions"] = (
                np.asarray(raw_cell, dtype=np.float64).reshape(9).copy()
            )
        else:
            params["cell_dimensions"] = np.zeros(9, dtype=np.float64)
        params["cell_periodic"] = np.broadcast_to(pbc, (3,)).astype(np.int32).copy()
        params.update(self.parameters)
        if fmax is not None:
            params["T_dimer"] = float(fmax)
        if self.convergence_force_norm is not None:
            params["convergence_force_norm"] = self.convergence_force_norm
        if steps is not None:
            params["num_bigiter"] = int(steps)
        self.parameters_used = {
            k: v
            for k, v in params.items()
            if k != "report_level" and isinstance(v, (bool, int, float, str))
        }
        self.cell_dimensions = np.asarray(
            params["cell_dimensions"], dtype=np.float64
        ).copy()
        self.cell_periodic = np.asarray(params["cell_periodic"], dtype=np.int32).copy()

        # The dimer's coordinates, observations and orientation cover the
        # moving atoms only; the potential still sees every atom.
        moving = self._moving
        frozen = np.setdiff1d(np.arange(n_atoms), moving).astype(int)
        n_moving = len(moving)
        cols = (3 * moving[:, None] + np.arange(3)).reshape(-1)
        cfg = make_atoms_configuration(
            self.atoms,
            gp_params={
                "actdist_fro": params.get("actdist_fro", -1.0),
                "gp_nonperiodic": bool(params.get("gp_nonperiodic", False)),
            },
            frozen_indices=frozen.tolist(),
        )
        self.atoms_config = cfg
        positions_flat = (
            self.atoms.get_positions()[moving].reshape(1, -1).astype(np.float64)
        )
        if self.gp.n_observations > 0:
            full = self.gp.to_observation()
            init_obs = Observation()
            init_obs.R = np.ascontiguousarray(np.asarray(full.R)[:, cols])
            init_obs.E = np.asarray(full.E)
            init_obs.G = np.ascontiguousarray(np.asarray(full.G)[:, cols])
        else:
            init_obs = Observation()
            init_obs.R = np.zeros((0, 3 * n_moving), dtype=np.float64)
            init_obs.E = np.zeros((0, 1), dtype=np.float64)
            init_obs.G = np.zeros((0, 3 * n_moving), dtype=np.float64)

        init_middle = Observation()
        init_middle.R = positions_flat
        init_middle.E = np.zeros((0, 1), dtype=np.float64)
        init_middle.G = np.zeros((0, 3 * n_moving), dtype=np.float64)

        orient_flat = self.orient[moving].reshape(1, -1).astype(np.float64)

        dimer = AtomicDimer()
        dimer.initialize(params, init_obs, init_middle, orient_flat, cfg)
        # Apply the layered chain to the dimer's internal GP
        dimer_gp = dimer.get_gpr_model()
        if dimer_gp is not None:
            self.gp.chain._apply_to_gpr_model(dimer_gp)
            profile = resolve_model_profile(self.model_profile)
            if profile is not None:
                dimer_gp.set_model_profile(profile)

        if max_oracle_calls is not None:
            dimer.set_max_oracle_calls(int(max_oracle_calls))
        if max_wall_seconds is not None:
            dimer.set_max_wall_seconds(float(max_wall_seconds))

        potential = PotentialWrapper(self._make_force_callback())

        t0 = time.time()
        dimer.execute(potential)
        self.elapsed_s = time.time() - t0

        final_coord = np.asarray(
            dimer.get_final_coord_of_mid_point(), dtype=np.float64
        ).reshape(-1)
        if final_coord.size == 3 * n_moving:
            # Only the moving atoms are written back: the fixed ones keep
            # their input coordinates exactly.
            positions = self.atoms.get_positions()
            positions[moving] = final_coord.reshape(n_moving, 3)
            self.atoms.set_positions(positions, apply_constraint=False)
        elif final_coord.size != 0:
            raise RuntimeError(
                "AtomicDimer returned a final coordinate vector with "
                f"{final_coord.size} entries for {n_moving} moving atoms"
            )

        for attr, target in (
            ("oracle_calls", "get_total_force_calls"),
            ("outer_iterations", "get_iterations"),
            ("energy_eV", "get_final_energy"),
        ):
            setattr(self, attr, type(getattr(self, attr))(getattr(dimer, target)()))
        zero_level = getattr(dimer, "get_energy_zero_level", None)
        if callable(zero_level):
            self.energy_zero_level = float(zero_level())
        self.curvature = float("nan")
        curvature = getattr(dimer, "get_final_curvature", None)
        if callable(curvature) and self.outer_iterations > 0:
            self.curvature = float(curvature())
        gradient = getattr(dimer, "get_final_gradient_at_mid_point", None)
        self.forces = np.zeros((n_atoms, 3))
        if callable(gradient):
            final_gradient = np.asarray(gradient(), dtype=np.float64).reshape(-1)
            if final_gradient.size == 3 * n_moving:
                self.forces[moving] = -final_gradient.reshape(n_moving, 3)
            elif final_gradient.size != 0:
                raise RuntimeError(
                    "AtomicDimer returned a final gradient with "
                    f"{final_gradient.size} entries for {n_moving} moving atoms"
                )
        self.final_orient = np.array(self.orient)
        final_orientation = getattr(dimer, "get_final_orientation", None)
        if callable(final_orientation):
            flat = np.asarray(final_orientation(), dtype=np.float64).reshape(-1)
            if flat.size == 3 * n_moving:
                self.final_orient = np.zeros((n_atoms, 3))
                self.final_orient[moving] = flat.reshape(n_moving, 3)
            elif flat.size != 0:
                raise RuntimeError(
                    "AtomicDimer returned a final orientation with "
                    f"{flat.size} entries for {n_moving} moving atoms"
                )
        self.converged = bool(dimer.get_converged())
        cert = getattr(dimer, "get_force_stop_certified", None)
        self.certified = bool(cert()) if callable(cert) else False
        cert_calls = getattr(dimer, "get_force_stop_certificate_calls", None)
        self.n_certificate_calls = int(cert_calls()) if callable(cert_calls) else 0
        reason = getattr(dimer, "get_termination_reason", None)
        self.termination_reason = (
            str(reason())
            if callable(reason)
            else ("force_converged" if self.converged else "unspecified")
        )

        # Refit the shared GP on the post-Dimer observation set so
        # downstream NEB stages and free-energy analyses see a
        # fully-trained surrogate.
        if self.gp.n_observations > 0:
            self.gp.fit()

        return self.converged

    def __repr__(self) -> str:
        if np.isfinite(self.energy_eV):
            return (
                f"GPDimer(n_atoms={len(self.atoms)}, "
                f"chain={self.gp.chain.label!r}, "
                f"warm_started={self.warm_started}, "
                f"energy_eV={self.energy_eV:.4f}, "
                f"oracle_calls={self.oracle_calls}, "
                f"converged={self.converged})"
            )
        return (
            f"GPDimer(n_atoms={len(self.atoms)}, "
            f"chain={self.gp.chain.label!r}, "
            f"warm_started={self.warm_started}, <not yet run>)"
        )
