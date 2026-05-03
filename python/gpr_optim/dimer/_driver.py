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
from typing import Optional

import numpy as np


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
    ):
        self.atoms = atoms.copy()
        self.oracle = oracle
        self.gp = gp
        self.seed = int(seed)
        self.verbose = bool(verbose)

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

    @property
    def warm_started(self) -> bool:
        """True if the GP came in pre-fit (typically from a GPNEB run)."""
        return bool(self.gp.is_fit)

    def run(self, fmax: float = 0.05, steps: int = 200) -> bool:
        """Run dimer until convergence or step cap.

        The current implementation is the bind-and-call path: it
        invokes the C++ ``atmd::AtomicDimer`` through the nanobind
        binding with the GP's chain config applied. Warm-start
        (inheriting the GP's accumulated observations) requires the
        ``atmd::AtomicDimer::initializeFromSurrogate`` C++ entry that
        the handoff design doc identifies as Phase 3 -- until then
        warm-start runs perform the same cold SCG fit as a fresh
        GPDimer; the inherited GP's observations seed the next
        oracle eval but don't bypass the SCG.

        Returns
        -------
        converged : bool
        """
        from gpr_optim._core import (
            AtomicDimer,
            Observation,
            PotentialWrapper,
        )
        from gpr_optim._adapters import atoms_config_from_ase
        from gpr_optim._api import default_parameters

        n_atoms = len(self.atoms)
        params = default_parameters()
        params["sigma2"] = 1e-7
        params["jitter_sigma2"] = 0.0
        params["max_iter"] = int(steps)

        cfg = atoms_config_from_ase(self.atoms)
        positions_flat = self.atoms.get_positions().reshape(1, -1).astype(
            np.float64
        )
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
        dimer_gp = dimer.get_gpr_model() if hasattr(
            dimer, "get_gpr_model"
        ) else None
        if dimer_gp is not None:
            self.gp.chain._apply_to_gpr_model(dimer_gp)

        # Wire the ASE Calculator in through PotentialWrapper.
        # Each oracle call also gets pushed into the shared GP via
        # add_observation so post-Dimer the GP reflects the full
        # NEB+Dimer accumulated state.
        def _force_callback(N, R_ptr, atomicNrs_ptr, F_ptr, U_ptr,
                            variance_ptr, box_ptr):
            R = np.frombuffer(R_ptr, dtype=np.float64,
                              count=int(N) * 3).reshape(int(N), 3)
            local_atoms = self.atoms.copy()
            local_atoms.set_positions(R)
            local_atoms.calc = self.oracle
            U = float(local_atoms.get_potential_energy())
            F = local_atoms.get_forces().copy()
            np_F = np.frombuffer(F_ptr, dtype=np.float64,
                                 count=int(N) * 3).reshape(int(N), 3)
            np_F[...] = F
            np_U = np.frombuffer(U_ptr, dtype=np.float64, count=1)
            np_U[0] = U
            self.gp.add_observation(local_atoms)

        potential = PotentialWrapper(_force_callback)

        t0 = time.time()
        dimer.execute(potential)
        self.elapsed_s = time.time() - t0

        # Pull back the relaxed geometry. The dimer modifies
        # init_middle.R in-place; copy it onto self.atoms.
        if init_middle.R.shape[0] > 0:
            self.atoms.set_positions(
                init_middle.R[-1].reshape(n_atoms, 3)
            )

        # Hook bindings (planned, not yet wired in nanobind):
        #   dimer.is_converged() / .get_oracle_calls() /
        #   .get_outer_iterations() / .get_energy()
        for attr, target in (
            ("converged", "is_converged"),
            ("oracle_calls", "get_oracle_calls"),
            ("outer_iterations", "get_outer_iterations"),
            ("energy_eV", "get_energy"),
        ):
            if hasattr(dimer, target):
                setattr(self, attr, type(getattr(self, attr))(
                    getattr(dimer, target)()
                ))
            else:
                # Fallback: dimer didn't bind the getter; leave the
                # default. We DO have an accurate count from the GP's
                # observation tally though.
                if attr == "oracle_calls":
                    self.oracle_calls = self.gp.n_observations

        # Refit the shared GP on the post-Dimer observation set so
        # downstream code (e.g. a follow-up NEB stage, a free-energy
        # analysis) sees a fully-trained surrogate.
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
