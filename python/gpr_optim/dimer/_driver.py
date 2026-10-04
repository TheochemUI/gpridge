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

from gpr_optim.baker_board import (
    PUBLICATION_MODEL_PROFILE,
    resolve_model_profile,
)


class GPDimer:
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
    orient : (n_atoms, 3) array, optional
        Initial dimer orientation. Defaults to a deterministic
        Gaussian seeded by ``seed``.
    seed : int, default 42
    model_profile : str or GPModelProfile or None
        Forwarded to the dimer's GP via ``set_model_profile``. The
        default ``None`` leaves the library profile. ``gprd_zbl`` is the Baker production board spelling.
        ``None`` leaves the library default.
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
    ):
        self.atoms = atoms.copy()
        self.oracle = oracle
        self.gp = gp
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.model_profile = model_profile

        n_atoms = len(self.atoms)
        if orient is None:
            rng = np.random.default_rng(self.seed)
            v = rng.standard_normal((n_atoms, 3))
            v /= np.linalg.norm(v)
            v *= 0.01  # match gprd's default --magnitude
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

    @property
    def warm_started(self) -> bool:
        """True if the GP came in pre-fit (typically from a GPNEB run)."""
        return bool(self.gp.is_fit)

    def _make_force_callback(self):
        from gpr_optim.ase_bridge import dimer_force_fn_from_calculator

        return dimer_force_fn_from_calculator(self.atoms, self.oracle, gp=self.gp)

    def run(
        self,
        fmax: float = 0.05,
        steps: int = 200,
        max_oracle_calls: Optional[int] = None,
    ) -> bool:
        """Run dimer until convergence or a limit.

        ``fmax`` is the force criterion (eV/A) and ``steps`` bounds the
        outer relaxation phases. ``max_oracle_calls`` optionally bounds
        the true potential evaluations. Whichever limit is reached first
        ends the search unconverged: ``run`` returns ``False`` and
        :attr:`termination_reason` names the cause. A diatomic or any
        system without a first-order saddle ends this way too.

        The driver invokes the C++ ``atmd::AtomicDimer`` through the
        nanobind binding, seeds it with the shared GP observations, and
        applies the GP's layered-chain config to the dimer's internal model.

        Returns
        -------
        converged : bool
        """
        from gpr_optim._core import (
            AtomicDimer,
            Observation,
            PotentialWrapper,
        )
        from gpr_optim._api import default_parameters
        from gpr_optim.ase_bridge import make_atoms_configuration

        from gpr_optim._core import canonical_dimer_parameters

        n_atoms = len(self.atoms)
        params = default_parameters()
        # default_parameters() leaves the dimer separation, the rotation and
        # translation methods and every tolerance at zero; the search needs
        # the settings gprd runs with.
        params.update(canonical_dimer_parameters(1 if self.verbose else 0))
        params["T_dimer"] = float(fmax)
        params["num_bigiter"] = int(steps)
        params["sigma2"] = 1e-7
        params["jitter_sigma2"] = 0.0

        cfg = make_atoms_configuration(
            self.atoms, gp_params={"actdist_fro": params.get("actdist_fro", -1.0)}
        )
        positions_flat = self.atoms.get_positions().reshape(1, -1).astype(np.float64)
        if self.gp.n_observations > 0:
            init_obs = self.gp.to_observation()
        else:
            init_obs = Observation()
            init_obs.R = np.zeros((0, 3 * n_atoms), dtype=np.float64)
            init_obs.E = np.zeros((0, 1), dtype=np.float64)
            init_obs.G = np.zeros((0, 3 * n_atoms), dtype=np.float64)

        init_middle = Observation()
        init_middle.R = positions_flat
        init_middle.E = np.zeros((0, 1), dtype=np.float64)
        init_middle.G = np.zeros((0, 3 * n_atoms), dtype=np.float64)

        orient_flat = self.orient.reshape(1, -1).astype(np.float64)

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
        self.elapsed_s = time.time() - t0

        final_coord = np.asarray(
            dimer.get_final_coord_of_mid_point(), dtype=np.float64
        ).reshape(-1)
        if final_coord.size == 3 * n_atoms:
            self.atoms.set_positions(final_coord.reshape(n_atoms, 3))
        elif final_coord.size != 0:
            raise RuntimeError(
                "AtomicDimer returned a final coordinate vector with "
                f"{final_coord.size} entries for {n_atoms} atoms"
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
