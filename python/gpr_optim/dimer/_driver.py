# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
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

from gpr_optim._observers import ObservableDriver
from gpr_optim.baker_board import (
    resolve_model_profile,
)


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


def dimer_run_parameters(fmax: float, steps: Optional[int], *, verbose: bool):
    """Parameters for one dimer search.

    The outer-phase budget is ``canonical_dimer_parameters`` unless
    ``steps`` is set. That dict is filled from the C++ canonical config,
    so Python does not keep a second default.
    """
    from gpr_optim._api import default_parameters
    from gpr_optim._core import canonical_dimer_parameters

    params = default_parameters()
    params.update(canonical_dimer_parameters(1 if verbose else 0))
    params["T_dimer"] = float(fmax)
    if steps is not None:
        params["num_bigiter"] = int(steps)
    params["sigma2"] = 1e-7
    params["jitter_sigma2"] = 0.0
    return params


class GPDimer(ObservableDriver):
    """GP-accelerated Dimer saddle search.

    Parameters
    ----------
    atoms : ase.Atoms
        Initial geometry. For warm-start (GPNEB handoff) pass the
        climbing image; for cold start pass any structure near the
        suspected saddle.
    oracle : ase.calculators.Calculator
        The expensive force/energy provider.
    gp : gpr_optim.gp.GaussianProcess
        Shared GP. If pre-fit (e.g. handed off from a GPNEB run),
        the dimer skips the cold-start SCG fit and warm-starts from
        the inherited theta + observations.
    orient : numpy.ndarray, optional
        Initial dimer orientation, shape ``(n_atoms, 3)``. Defaults to a deterministic
        Gaussian seeded by ``seed``.
    seed : int, default 42
    model_profile : str or GPModelProfile or None
        Forwarded to the dimer's GP via ``set_model_profile``. The
        default ``None`` leaves the library profile. ``gprd_zbl`` is the
        Baker production board spelling.
    logfile : str, file-like or None
        One line per oracle call, as an ASE optimizer logs its steps
        (``"-"`` is stdout).
    trajectory : str or None
        A path is a readcon trajectory. Every oracle-evaluated geometry
        is appended with its energy and forces. An object with a
        ``write`` method may be passed instead.

    Notes
    -----
    :meth:`~gpr_optim._observers.ObservableDriver.attach` registers observers called every ``interval`` oracle
    calls. The dimer loop runs in C++, so an oracle evaluation is the
    step unit; see :mod:`gpr_optim._observers`.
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
    ):
        self.atoms = atoms.copy()
        self.oracle = oracle
        self.gp = gp
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.model_profile = model_profile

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

        # Populated by .run()
        self.converged = False
        self.oracle_calls = 0
        self.outer_iterations = 0
        self.energy_eV = float("nan")
        self.elapsed_s = float("nan")
        self.termination_reason = "not_run"
        self._init_observers("GPDimer", logfile, trajectory)

    @property
    def warm_started(self) -> bool:
        """True if the GP came in pre-fit (typically from a GPNEB run)."""
        return bool(self.gp.is_fit)

    def _make_force_callback(self):
        from gpr_optim.ase_bridge import dimer_force_fn_from_calculator

        return dimer_force_fn_from_calculator(
            self.atoms, self.oracle, gp=self.gp, observers=self.observers
        )

    def run(
        self,
        fmax: float = 0.05,
        steps: Optional[int] = None,
        max_oracle_calls: Optional[int] = None,
    ) -> bool:
        """Run dimer until convergence or a limit.

        ``fmax`` is the force criterion (eV/A). ``steps`` overrides the
        outer-phase budget. The default is the canonical budget from
        ``canonical_dimer_parameters`` (the C++ config gprd uses), not a
        second number kept in Python. ``max_oracle_calls`` optionally
        bounds the true potential evaluations. Whichever limit is reached
        first ends the search unconverged: ``run`` returns ``False`` and
        ``termination_reason`` names the cause. A diatomic or any system
        without a first-order saddle ends this way too.

        The driver invokes the C++ ``atmd::AtomicDimer`` through the
        nanobind binding, seeds it with the shared GP observations, and
        applies the GP's layered-chain config to the dimer's internal model.

        A force stop does not measure the index. ``resume_after_index``
        runs that stencil only when a certificate has already read
        ``higher_order`` or ``unresolved``.

        Returns
        -------
        converged : bool
        """
        from gpr_optim._core import (
            AtomicDimer,
            Observation,
            PotentialWrapper,
        )
        from gpr_optim.ase_bridge import make_atoms_configuration

        n_atoms = len(self.atoms)
        params = dimer_run_parameters(fmax, steps, verbose=self.verbose)

        # The dimer's coordinates, observations and orientation cover the
        # moving atoms only; the potential still sees every atom.
        moving = self._moving
        frozen = np.setdiff1d(np.arange(n_atoms), moving).astype(int)
        n_moving = len(moving)
        cols = (3 * moving[:, None] + np.arange(3)).reshape(-1)
        cfg = make_atoms_configuration(
            self.atoms,
            gp_params={"actdist_fro": params.get("actdist_fro", -1.0)},
            frozen_indices=frozen.tolist(),
        )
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

        potential = PotentialWrapper(self._make_force_callback())

        t0 = time.time()
        dimer.execute(potential)
        self._dimer = dimer
        self._potential = potential
        self.elapsed_s = time.time() - t0
        self._write_back(dimer)

        # Refit the shared GP on the post-Dimer observation set so
        # downstream NEB stages and free-energy analyses see a
        # fully-trained surrogate.
        if self.gp.n_observations > 0:
            self.gp.fit()

        return self.converged

    def resume_after_index(self, index: str) -> bool:
        """Continue only when a certificate read higher-order or unresolved.

        A first-order certificate does not spend another stencil. The
        continuation is the shared force-stop certificate: the step is the
        force tolerance over the measured curvature, and a higher-order
        point is left along its extra negative mode. New oracle rows are
        refit into the shared GP, as after ``run``.
        """
        if index not in ("higher_order", "unresolved"):
            return self.converged
        dimer = getattr(self, "_dimer", None)
        potential = getattr(self, "_potential", None)
        if dimer is None or potential is None or not self.converged:
            return self.converged
        observed = self.gp.n_observations
        started = time.time()
        dimer.certify_indexed_saddle(potential)
        self.elapsed_s = float(self.elapsed_s) + (time.time() - started)
        self._write_back(dimer)
        # The certificate callback appends the same way the search does.
        # run() refits afterwards; leave the shared model on that set too.
        if self.gp.n_observations > observed:
            self.gp.fit()
        return self.converged

    def _write_back(self, dimer) -> None:
        moving = self._moving
        n_moving = len(moving)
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
        reason = getattr(dimer, "get_termination_reason", None)
        self.termination_reason = (
            str(reason())
            if callable(reason)
            else ("force_converged" if self.converged else "unspecified")
        )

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
