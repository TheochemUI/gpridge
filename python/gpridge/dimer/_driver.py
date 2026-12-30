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
from typing import Any, Optional

import numpy as np

from gpridge._observers import ObservableDriver
from gpridge.baker_board import (
    resolve_model_profile,
)


_FORCE_NORMS = ("l2", "linf", "max_force_on_atom")


def _final_orientation(dimer, n_atoms: int, moving: np.ndarray) -> np.ndarray:
    """Unit mode laid out like the positions. A missing getter leaves NaN."""
    blank = np.full((n_atoms, 3), np.nan)
    orient_of = getattr(dimer, "get_final_orientation", None)
    if not callable(orient_of):
        return blank
    raw = np.asarray(orient_of(), dtype=np.float64).reshape(-1)
    n_moving = len(moving)
    if raw.size == 0:
        return blank
    if raw.size != 3 * n_moving:
        raise RuntimeError(
            "AtomicDimer returned a final orientation with "
            f"{raw.size} entries for {n_moving} moving atoms"
        )
    mode = np.zeros((n_atoms, 3), dtype=np.float64)
    mode[moving] = raw.reshape(n_moving, 3)
    norm = float(np.linalg.norm(mode))
    if norm > 0.0 and np.isfinite(norm):
        mode /= norm
    return mode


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
    from gpridge.integrations import GeometryError, fixed_mask_from_constraints

    try:
        fixed = fixed_mask_from_constraints(atoms.constraints, len(atoms))
    except GeometryError as error:
        raise ValueError(str(error)) from error
    if fixed.all():
        raise ValueError("GPDimer needs at least one atom that is not fixed")
    return np.flatnonzero(fixed).tolist()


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
    gp : gpridge.gp.GaussianProcess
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
    vibrational_stencil : {"full", "vibrational", "lanczos"}, default "full"
        Coordinates the force-stop stencil displaces, or ``"lanczos"`` for
        rgsaddle block-Lanczos index certification. ``"full"`` measures
        every Cartesian coordinate. ``"vibrational"`` measures only the
        vibrational directions and can call a borderline mode resolved
        where ``"full"`` calls it unresolved. A lone atom is measured in
        every coordinate either way.
    use_sella_internal : bool, default False
        Use automatic redundant-internal Sella partitioned-RFO with analytic
        GP Hessian-vector products for the surrogate relaxation inside
        ``AtomicDimer`` instead of the dimer rotation and bounded translation
        loop.
    convergence_force_norm : {"l2", "linf", "max_force_on_atom"}, optional
        Norm of the midpoint force that ``fmax`` is compared with. The
        default ``None`` keeps the L2 norm of the whole force vector.
        ``"linf"`` is the largest absolute component and
        ``"max_force_on_atom"`` the largest per-atom force magnitude. A
        :class:`~gpridge._core.ConvergenceNorm` member is accepted too.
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
    :attr:`absolute_energy_eV` is the oracle energy at the final midpoint.
    :attr:`final_orientation` is the unit unstable mode, with the same shape
    and atom order as the positions, and :attr:`curvature` is the curvature
    along that mode.

    :meth:`~gpridge._observers.ObservableDriver.attach` registers
    observers that run every ``interval`` oracle calls. The dimer loop runs
    in C++, so an oracle evaluation is the step unit; see
    :mod:`gpridge._observers`.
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
        init_data=None,
        vibrational_stencil: str = "full",
        use_sella_internal: bool = False,
    ):
        self.atoms = atoms.copy()
        """Working copy of the start geometry. After :meth:`run` it holds the
        final midpoint geometry, without a calculator."""
        self.oracle = oracle
        """The calculator that measures the true energy and forces."""
        self.gp = gp
        """The shared :class:`~gpridge.gp.GaussianProcess`. :meth:`run`
        adds the oracle observations to it and refits it."""
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.model_profile = model_profile
        self.convergence_force_norm = _resolve_force_norm(convergence_force_norm)
        self.init_data = init_data
        self.use_sella_internal = bool(use_sella_internal)
        self.vibrational_stencil = str(vibrational_stencil).lower()
        if self.vibrational_stencil not in ("full", "vibrational", "lanczos"):
            raise ValueError(
                "vibrational_stencil must be full, vibrational, or lanczos"
            )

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
            raw = np.asarray(orient, dtype=np.float64)
            width = 3 * n_atoms
            if raw.shape == (n_atoms, 3):
                v = np.ascontiguousarray(raw)
            elif raw.shape in ((width,), (width, 1), (1, width)):
                v = np.ascontiguousarray(raw.reshape(width)).reshape(n_atoms, 3)
            else:
                raise ValueError(
                    f"orient must have shape ({n_atoms}, 3) or ({width},), "
                    f"got {tuple(int(axis) for axis in raw.shape)}"
                )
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
        self.absolute_energy_eV = float("nan")
        """Oracle energy of the final midpoint in eV. :attr:`energy_eV` stays
        relative to the first oracle call. ``nan`` until :meth:`run`."""
        self.curvature = float("nan")
        """Curvature along :attr:`final_orientation`, in eV/Angstrom^2.
        ``nan`` until :meth:`run` has finished."""
        self.final_orientation = np.full((n_atoms, 3), np.nan)
        """Unit unstable mode, shape ``(n_atoms, 3)``, same atom order as
        the positions. Fixed atoms are zero. ``nan`` until :meth:`run`."""
        self.elapsed_s = float("nan")
        """Wall-clock time of the C++ search in seconds. ``nan`` until
        :meth:`run` has finished."""
        self.termination_reason = "not_run"
        """Why the last search stopped, as a short name such as
        ``"force_converged"``, ``"iteration_budget"`` or ``"oracle_budget"``.
        ``"not_run"`` before :meth:`run`."""
        self._init_observers("GPDimer", logfile, trajectory)

    @property
    def warm_started(self) -> bool:
        """True when the GP is fitted at the time of the call.

        A GP that a :class:`~gpridge.neb.GPNEB` run has fitted gives True
        before :meth:`run`. Read it before the search: :meth:`run` fits the
        GP, so the value is True afterwards for every GP.
        """
        return bool(self.gp.is_fit)

    def _make_force_callback(self):
        from gpridge.ase_bridge import dimer_force_fn_from_calculator

        return dimer_force_fn_from_calculator(
            self.atoms, self.oracle, gp=self.gp, observers=self.observers
        )

    def run(
        self,
        fmax: float = 0.05,
        steps: int = 200,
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
        fmax : float, default 0.05
            Force criterion in eV/Angstrom: the search stops as converged when
            the norm of the force on the dimer midpoint, the L2 norm unless
            ``convergence_force_norm`` selects another, is below it.
        steps : int, default 200
            Limit on the outer relaxation phases, the alternations between the
            surrogate and the oracle.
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
        from gpridge._core import (
            AtomicDimer,
            Observation,
            PotentialWrapper,
        )
        from gpridge._api import default_parameters
        from gpridge.ase_bridge import make_atoms_configuration
        from gpridge._core import canonical_dimer_parameters

        n_atoms = len(self.atoms)
        params = default_parameters()
        # default_parameters() leaves the dimer separation, the rotation and
        # translation methods and every tolerance at zero; the search needs
        # the settings gprd runs with. The update also carries the published
        # Student-t prior parameters (prior_mu = 0, prior_nu = 20,
        # prior_s2 = 1), which initialize() copies onto the Student-t
        # magnitude, Gaussian length-scale, and log-normal priors before
        # data-bearing setHyperparameters() sets separate scales for
        # Student-t (target_variance) and Gaussian (seed_length_scale_**2).
        params.update(canonical_dimer_parameters(1 if self.verbose else 0))
        params["T_dimer"] = float(fmax)
        if self.convergence_force_norm is not None:
            params["convergence_force_norm"] = self.convergence_force_norm
        params["num_bigiter"] = int(steps)
        # initialize() installs cell_dimensions as the search cell.
        # Open axes are zero rows, which is the minimum-image form.
        raw_pbc = getattr(self.atoms, "pbc", None)
        if raw_pbc is None and hasattr(self.atoms, "get_pbc"):
            raw_pbc = self.atoms.get_pbc()
        if raw_pbc is None:
            raw_pbc = (False, False, False)
        periodic = np.asarray(raw_pbc, dtype=bool).reshape(-1)
        if periodic.size != 3:
            raise ValueError("pbc must contain 3 flags")
        periodic = periodic.reshape(3)
        cell = np.zeros((3, 3), dtype=np.float64)
        if periodic.any():
            cell = np.asarray(self.atoms.cell, dtype=np.float64).reshape(3, 3).copy()
            cell[~periodic] = 0.0
            rows = cell[periodic]
            if not np.isfinite(rows).all() or np.linalg.matrix_rank(rows) != len(rows):
                raise ValueError(
                    "a periodic dimer requires finite, linearly independent "
                    "cell vectors on its periodic axes"
                )
        params["cell_dimensions"] = np.ascontiguousarray(cell.reshape(9)).copy()
        params["cell_periodic"] = np.ascontiguousarray(periodic.astype(np.int32))

        # The dimer's coordinates, observations and orientation cover the
        # moving atoms only; the potential still sees every atom.
        moving = self._moving
        frozen = np.setdiff1d(np.arange(n_atoms), moving).astype(int)
        n_moving = len(moving)
        cfg = make_atoms_configuration(
            self.atoms,
            gp_params={"actdist_fro": params.get("actdist_fro", -1.0)},
            frozen_indices=frozen.tolist(),
        )
        positions_flat = (
            self.atoms.get_positions()[moving].reshape(1, -1).astype(np.float64)
        )
        from gpridge._api import _seed_observations

        full = _seed_observations(
            self.gp.to_observation() if self.gp.n_observations > 0 else None,
            None,
            self.init_data,
        )
        init_obs = Observation()
        if full is not None and np.asarray(full.R).shape[0] > 0:
            full_R = np.asarray(full.R)
            full_G = np.asarray(full.G)
            width = int(full_R.shape[1])
            # gprd stores one column per moving coordinate. A full-system
            # table still lines up when every atom is present. Any other
            # width is handed to AtomicDimer.initialize, which refuses it
            # with the same error as every other seed entry.
            if width == 3 * n_moving:
                cols = np.arange(width)
            elif width == 3 * n_atoms:
                cols = (3 * moving[:, None] + np.arange(3)).reshape(-1)
            else:
                cols = None
            if cols is None:
                init_obs.R = np.ascontiguousarray(full_R)
                init_obs.E = np.asarray(full.E).reshape(-1, 1)
                init_obs.G = np.ascontiguousarray(full_G)
            else:
                init_obs.R = np.ascontiguousarray(full_R[:, cols])
                init_obs.E = np.asarray(full.E).reshape(-1, 1)
                init_obs.G = np.ascontiguousarray(full_G[:, cols])
        else:
            init_obs.R = np.zeros((0, 3 * n_moving), dtype=np.float64)
            init_obs.E = np.zeros((0, 1), dtype=np.float64)
            init_obs.G = np.zeros((0, 3 * n_moving), dtype=np.float64)

        init_middle = Observation()
        init_middle.R = positions_flat
        init_middle.E = np.zeros((0, 1), dtype=np.float64)
        init_middle.G = np.zeros((0, 3 * n_moving), dtype=np.float64)

        moving_orient = np.ascontiguousarray(
            self.orient[moving].reshape(-1), dtype=np.float64
        )
        if moving_orient.size != 3 * n_moving or not np.isfinite(moving_orient).all():
            raise ValueError("dimer orientation must be finite for every moving atom")
        if float(np.linalg.norm(moving_orient)) == 0.0:
            raise ValueError("dimer orientation must be non-zero on the moving atoms")
        orient_flat = moving_orient.reshape(1, -1)

        dimer = AtomicDimer()
        dimer.initialize(params, init_obs, init_middle, orient_flat, cfg)
        # Apply the layered chain to the dimer's internal GP
        dimer_gp = dimer.get_gpr_model()
        if dimer_gp is not None:
            self.gp.chain._apply_to_gpr_model(dimer_gp)
            profile = resolve_model_profile(self.model_profile)
            if profile is not None:
                dimer_gp.set_model_profile(profile)
            from gpridge._api import install_dimer_kernel

            install_dimer_kernel(dimer, self.gp, self.init_data)

        if max_oracle_calls is not None:
            dimer.set_max_oracle_calls(int(max_oracle_calls))
        if max_wall_seconds is not None:
            dimer.set_max_wall_seconds(float(max_wall_seconds))
        dimer.set_vibrational_stencil(self.vibrational_stencil)
        if self.use_sella_internal:
            dimer.set_use_sella_internal(True)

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
            self.atoms.set_positions(positions)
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
        zero_of = getattr(dimer, "get_energy_zero_level", None)
        zero = float(zero_of()) if callable(zero_of) else 0.0
        self.absolute_energy_eV = float(self.energy_eV) + zero
        curvature_of = getattr(dimer, "get_final_curvature", None)
        self.curvature = (
            float(curvature_of()) if callable(curvature_of) else float("nan")
        )
        self.final_orientation = _final_orientation(dimer, n_atoms, moving)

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
