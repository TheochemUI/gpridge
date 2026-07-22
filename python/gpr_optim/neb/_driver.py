# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""GPNEB driver: list-of-images + oracle calculator + a GP."""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Sequence

import numpy as np


class GPNEB:
    """GP-accelerated NEB chain driver.

    Parameters
    ----------
    images : list[ase.Atoms]
        ``images[0]`` is the reactant, ``images[-1]`` is the product;
        the rest are intermediates. Same convention as
        ``ase.mep.NEB(images, ...)``.
    oracle : ase.calculators.Calculator
        The expensive force/energy provider. Called only when the GP
        decides it needs a ground-truth sample.
    gp : gpr_optim.gp.GaussianProcess
        The shared GP surrogate. Carries the uncertainty configuration and
        accumulates observations from this run; pass the SAME instance
        to a downstream `GPDimer` for warm-started refinement. Must be
        constructed before the driver. For example::

            from gpr_optim.gp import GaussianProcess
            gp = GaussianProcess(
                uncertainty="laplace",
                psis=True,
                psis_deterministic=True,
                use_delta=True,
                rff_features=512,
                hyperparameters="inla",
            )
            neb = GPNEB(images, oracle=petmad, gp=gp)
            neb.run(fmax=0.05)

    climb : bool, default True
    spring_constant : float, default 0.1
    seed : int, default 42
    use_idpp : bool, default True
    acquisition : str, default ``ucb``
        Library-historical default. For the recorded Baker-24 board use
        ``gpr_optim.production_baker_high_level_kwargs()`` (max_variance,
        use_mmf=False).
    """

    def __init__(
        self,
        images: Sequence,
        *,
        oracle,
        gp,
        climb: bool = True,
        spring_constant: float = 0.1,
        seed: int = 42,
        use_idpp: bool = True,
        verbose: bool = True,
        acquisition: str = "ucb",  # library default; production board uses max_variance
        geometric_spring: bool = False,
        use_sidpp: bool = False,
        sidpp_alpha: float = 0.33,
        use_mmf: bool = False,
        dimer_max_rot_iter: int = 0,
        dimer_eval_image1: bool = True,
        dimer_variance_tau_rel: float = 0.0,
        dimer_variance_tau_abs: float = 0.0,
        dimer_imspe_soft_threshold: float = 0.0,
        theta_shift_skip_tol: float = 0.0,
        theta_shift_skip_auto: bool = False,
    ):
        if len(images) < 3:
            raise ValueError(f"NEB needs >= 3 images; got {len(images)}")
        n_atoms = len(images[0])
        for i, img in enumerate(images):
            if len(img) != n_atoms:
                raise ValueError(
                    f"images[{i}] has {len(img)} atoms, images[0] has {n_atoms}"
                )

        self.images = list(images)
        self.oracle = oracle
        self.gp = gp
        self.climb = bool(climb)
        self.spring_constant = float(spring_constant)
        self.seed = int(seed)
        self.use_idpp = bool(use_idpp)
        self.verbose = bool(verbose)
        self.acquisition = str(acquisition).lower()
        self.geometric_spring = bool(geometric_spring)
        self.use_sidpp = bool(use_sidpp)
        self.sidpp_alpha = float(sidpp_alpha)
        self.use_mmf = bool(use_mmf)
        self.dimer_max_rot_iter = int(dimer_max_rot_iter)
        self.dimer_eval_image1 = bool(dimer_eval_image1)
        self.dimer_variance_tau_rel = float(dimer_variance_tau_rel)
        self.dimer_variance_tau_abs = float(dimer_variance_tau_abs)
        self.dimer_imspe_soft_threshold = float(dimer_imspe_soft_threshold)
        self.theta_shift_skip_tol = float(theta_shift_skip_tol)
        self.theta_shift_skip_auto = bool(theta_shift_skip_auto)

        # Populated by .run()
        self.converged = False
        self.dimer_oracle_calls = 0
        self.mmf_bursts = 0
        # Aggregate count (back-compat). Equal to
        #   oracle_calls_endpoints + oracle_calls_initial
        #   + oracle_calls_outer + oracle_calls_validation.
        # Use oracle_calls_to_convergence for the algorithmic-cost
        # number; the validation pass re-evaluates the converged
        # chain on the PES so the reported barrier matches a
        # classical-NEB number, but the algorithm already converged
        # by then so it is not part of cost-to-convergence.
        self.oracle_calls = 0
        self.oracle_calls_endpoints = 0
        self.oracle_calls_initial = 0
        self.oracle_calls_outer = 0
        self.oracle_calls_validation = 0
        self.oracle_calls_to_convergence = 0
        self.outer_iterations = 0
        self.max_energy_image = -1
        self.barrier_eV = float("nan")
        self.max_force_history: List[float] = []
        self.elapsed_s = float("nan")

    # ---- ASE-style affordances ------------------------------------

    @property
    def n_images(self) -> int:
        return len(self.images)

    @property
    def n_intermediate(self) -> int:
        return len(self.images) - 2

    def interpolate(self, method: str = "idpp") -> None:
        """Replace intermediate images with a C++ path-init step.

        Methods (nanobind free functions / NEBPath steps)::

            linear              -> neb_linear_path
            idpp                -> neb_idpp_path
            idpp_collective     -> neb_idpp_collective_path
            sidpp               -> neb_sidpp_path
            sidpp_geodesic      -> neb_sidpp_geodesic_path

        ``idpp`` is the production default. ASE is not used for path
        construction (same rule as pyeonclient: eOn-native path engines).
        """
        from gpr_optim._core import (
            neb_idpp_collective_path,
            neb_idpp_path,
            neb_linear_path,
            neb_sidpp_geodesic_path,
            neb_sidpp_path,
        )

        method_key = str(method).strip().lower().replace("-", "_")
        if method_key in ("", "idpp"):
            method_key = "idpp"
        n_atoms = len(self.images[0])
        n_intermediate = self.n_intermediate
        R0 = self.images[0].get_positions().reshape(-1).astype(np.float64)
        R1 = self.images[-1].get_positions().reshape(-1).astype(np.float64)

        if method_key == "linear":
            path = neb_linear_path(
                R0, R1, n_intermediate, float(self.spring_constant)
            )
        elif method_key == "idpp":
            path = neb_idpp_path(R0, R1, n_intermediate, n_atoms)
        elif method_key in ("idpp_collective", "collective_idpp", "s_idpp"):
            path = neb_idpp_collective_path(
                R0, R1, n_intermediate, n_atoms, float(self.spring_constant)
            )
        elif method_key == "sidpp":
            path = neb_sidpp_path(
                R0,
                R1,
                n_intermediate,
                n_atoms,
                float(self.spring_constant),
                float(self.sidpp_alpha),
            )
        elif method_key in ("sidpp_geodesic", "geodesic_sidpp", "geodesic"):
            path = neb_sidpp_geodesic_path(
                R0,
                R1,
                n_intermediate,
                n_atoms,
                float(self.spring_constant),
                float(self.sidpp_alpha),
            )
        else:
            raise ValueError(
                f"unknown path init method {method!r}; expected "
                "linear|idpp|idpp_collective|sidpp|sidpp_geodesic"
            )

        path = np.asarray(path, dtype=np.float64)
        if path.shape[0] != self.n_images:
            raise RuntimeError(
                f"path init returned {path.shape[0]} frames, "
                f"driver has {self.n_images} images"
            )
        for i, atoms in enumerate(self.images):
            atoms.set_positions(path[i].reshape(n_atoms, 3))

    def _initial_path_matrix(self) -> np.ndarray:
        return np.vstack(
            [
                atoms.get_positions().reshape(-1).astype(np.float64)
                for atoms in self.images
            ]
        )

    def run(
        self,
        fmax: float = 0.05,
        steps: int = 500,
        *,
        max_inner_iter_gp: int = 0,
        inner_conv_tol: float = 1e-3,
        lbfgs_max_move: float = 0.2,
        lbfgs_memory: int = 20,
        lbfgs_inverse_curvature: float = 0.01,
        lbfgs_finite_difference: float = 1e-6,
        lbfgs_auto_scale: bool = True,
        lbfgs_angle_reset: bool = True,
        lbfgs_distance_reset: bool = True,
        oie_hook_reparam: bool = True,
        reparam_period: int = 0,
        reparam_tol: float = -1.0,
    ) -> bool:
        """Run the GP-NEB outer loop and return whether ``fmax`` was reached.

        A nonpositive ``max_inner_iter_gp`` leaves the inner relaxation under
        its convergence, uncertainty, drift, and trust certificates. Positive
        values impose an explicit per-outer-iteration cap.
        """
        from gpr_optim._core import (
            AtomsConfiguration,
            GPNEBConfig,
            NEBMode,
            initialize_atoms_config,
        )
        from gpr_optim._api import default_gpr_parameters

        n_atoms = len(self.images[0])
        template = self.images[0].copy()

        # Wire the ASE Calculator (the oracle) into the GP-NEB callback.
        # As a SIDE EFFECT, also append every oracle eval into the
        # shared GP -- so when the run finishes, the GP carries the
        # accumulated training set ready for a downstream driver.
        def _oracle(positions_flat):
            atoms = template.copy()
            atoms.set_positions(
                np.asarray(positions_flat, dtype=np.float64).reshape(n_atoms, 3)
            )
            atoms.calc = self.oracle
            e = float(atoms.get_potential_energy())
            forces = atoms.get_forces().copy()
            self.gp.add_evaluated_observation(atoms, e, forces)
            return e, (-forces).reshape(-1).astype(np.float64)

        cfg = GPNEBConfig()
        cfg.mode = NEBMode.GP_OIE
        cfg.conv_tol = float(fmax)
        cfg.max_outer_iter = int(steps)
        cfg.max_inner_iter_gp = int(max_inner_iter_gp)
        cfg.inner_conv_tol = float(inner_conv_tol)
        cfg.lbfgs_max_move = float(lbfgs_max_move)
        cfg.lbfgs_memory = int(lbfgs_memory)
        cfg.lbfgs_inverse_curvature = float(lbfgs_inverse_curvature)
        cfg.lbfgs_finite_difference = float(lbfgs_finite_difference)
        cfg.lbfgs_auto_scale = bool(lbfgs_auto_scale)
        cfg.lbfgs_angle_reset = bool(lbfgs_angle_reset)
        cfg.lbfgs_distance_reset = bool(lbfgs_distance_reset)
        cfg.oie_hook_reparam = bool(oie_hook_reparam)
        cfg.reparam_period = int(reparam_period)
        cfg.reparam_tol = float(reparam_tol)
        cfg.spring_constant = self.spring_constant
        cfg.climbing_image = self.climb
        cfg.has_initial_path = True
        cfg.initial_path = self._initial_path_matrix()
        cfg.use_idpp = False
        cfg.use_sidpp = self.use_sidpp
        cfg.sidpp_alpha = self.sidpp_alpha
        cfg.use_geometric_spring = self.geometric_spring
        cfg.n_atoms = n_atoms
        cfg.seed = self.seed
        cfg.verbose = self.verbose
        cfg.theta_shift_skip_tol = self.theta_shift_skip_tol
        cfg.theta_shift_skip_auto = self.theta_shift_skip_auto
        # Map acquisition string -> enum. AcquisitionType ships with the
        # in-tree _core module; a stale compiled extension raises here
        # rather than silently ignoring the requested acquisition.
        from gpr_optim._core import AcquisitionType

        _acq_map = {
            "ucb": AcquisitionType.UCB,
            "maxvar": AcquisitionType.MaxVariance,
            "max-variance": AcquisitionType.MaxVariance,
            "max_variance": AcquisitionType.MaxVariance,
            "maxforce": AcquisitionType.MaxForce,
            "max-force": AcquisitionType.MaxForce,
            "max_force": AcquisitionType.MaxForce,
            "ts": AcquisitionType.ThompsonSampling,
            "thompson": AcquisitionType.ThompsonSampling,
            "thompson_sampling": AcquisitionType.ThompsonSampling,
            "ei": AcquisitionType.ExpectedImprovement,
            "expected_improvement": AcquisitionType.ExpectedImprovement,
            "imspe": AcquisitionType.IMSPE,
        }
        if self.acquisition not in _acq_map:
            raise ValueError(
                f"unknown acquisition {self.acquisition!r}; "
                f"expected one of {sorted(_acq_map)}"
            )
        cfg.acquisition = _acq_map[self.acquisition]
        self.gp.chain._apply_to_neb_config(cfg)

        R_initial = self.images[0].get_positions().reshape(-1).astype(np.float64)
        R_final = self.images[-1].get_positions().reshape(-1).astype(np.float64)

        # Build the (gp_params, atoms_config) pair the GP-OIE branch
        # needs for its internal GP. Without these the C++ gpNEB falls
        # back to legacy AIE (oracle every image every iter, no GP).
        gp_params = default_gpr_parameters()
        atom_types = template.get_atomic_numbers().tolist()
        unique_types = sorted(set(atom_types))
        type_map = {t: i for i, t in enumerate(unique_types)}
        mapped = np.array([type_map[t] for t in atom_types], dtype=np.uint32)
        ac = AtomsConfiguration()
        ac.positions = template.get_positions().reshape(1, -1).astype(np.float64)
        ac.is_frozen = np.zeros((1, n_atoms), dtype=np.uint8)
        ac.id = np.arange(n_atoms, dtype=np.uint32).reshape(1, n_atoms)
        ac.atomic_nrs = np.array(atom_types, dtype=np.int32).reshape(1, n_atoms)
        initialize_atoms_config(
            ac,
            mapped,
            ac.positions.copy(),
            float(gp_params.get("actdist_fro", -1.0)),
            len(unique_types),
        )

        t0 = time.time()
        # Always run through run_ocineb: it carries the
        # ActiveLearningSession that owns the per-image GPs. The
        # per-image GP is the production design -- it is what lets a
        # dense chain converge (the no-session gp_neb path kinks at
        # high image count). use_mmf only gates whether the dimer
        # burst phase fires on top; the per-image GP machinery is
        # active either way.
        from gpr_optim._core import OCINEBConfig, run_ocineb

        oci_cfg = OCINEBConfig()
        oci_cfg.use_mmf = bool(self.use_mmf)
        oci_cfg.force_tolerance = float(fmax)
        oci_cfg.dimer_max_rot_iter = self.dimer_max_rot_iter
        oci_cfg.dimer_eval_image1 = self.dimer_eval_image1
        oci_cfg.dimer_variance_tau_rel = self.dimer_variance_tau_rel
        oci_cfg.dimer_variance_tau_abs = self.dimer_variance_tau_abs
        oci_cfg.dimer_imspe_soft_threshold = self.dimer_imspe_soft_threshold
        oci = run_ocineb(
            _oracle,
            R_initial,
            R_final,
            self.n_intermediate,
            cfg,
            oci_cfg,
            gp_params,
            ac,
        )
        result = oci.neb_result
        self.dimer_oracle_calls = int(oci.dimer_oracle_calls)
        self.mmf_bursts = int(oci.mmf_bursts)
        self.elapsed_s = time.time() - t0

        # Push relaxed geometries back into self.images
        for i in range(self.n_images):
            positions = result.image_positions(i)
            self.images[i].set_positions(positions.reshape(-1, 3))
            self.images[i].info["energy"] = float(result.image_energies()[i])
            self.images[i].info["image_index"] = i
            self.images[i].info["is_endpoint"] = i == 0 or i == self.n_images - 1

        self.converged = bool(result.converged)
        self.oracle_calls = int(result.oracle_calls)
        # Split counters: only available on bindings >= the
        # oracle-bucket split. Old C-API builds (no fields) silently
        # keep the legacy aggregate in oracle_calls and zero in the
        # buckets.
        for _bucket in (
            "oracle_calls_endpoints",
            "oracle_calls_initial",
            "oracle_calls_outer",
            "oracle_calls_validation",
            "oracle_calls_to_convergence",
        ):
            setattr(
                self,
                _bucket,
                int(getattr(result, _bucket, 0)),
            )
        self.outer_iterations = int(result.outer_iterations)
        self.max_energy_image = int(result.max_energy_image)
        self.barrier_eV = float(result.barrier_energy)
        self.max_force_history = list(result.max_force_history)

        # Final fit so the shared GP reflects the post-NEB state.
        # add_observation appended one row per oracle eval inside
        # _oracle above; fit() retrains theta on the full set so the
        # GP is immediately usable as a Calculator + by downstream
        # drivers.
        if self.gp.n_observations > 0:
            self.gp.fit()

        return self.converged

    # ---- Output: readcon multi-frame chain --------------------------

    def write_con(self, path) -> None:
        """Write the relaxed chain as a multi-frame readcon-spec-v2 .con.

        Each image becomes one frame; the JSON metadata line carries
        ``energy``, ``neb_band`` (run id, set to 0 for a single
        chain), ``neb_bead`` (image index), and ``generator``
        ("gpneb:<chain_label>"). Consumed by ``rgpycrumbs.eon.plt_neb``
        and ``chemparseplot.plot.neb`` directly -- no separate .dat
        sidecar needed since spec v2 carries the per-frame energy.

        Requires the ``readcon`` Python module (the official binding
        of LODE/readcon-core). ASE's built-in con writer is NOT used
        here because it doesn't emit the spec-v2 JSON header line.
        """
        try:
            import readcon
        except ImportError as exc:
            raise ImportError(
                "writing NEB chains as .con requires the `readcon` PyPI "
                "package; pip install readcon"
            ) from exc

        if not np.isfinite(self.barrier_eV):
            raise RuntimeError("call .run() before write_con()")

        # Build per-frame readcon.ConFrame objects from self.images.
        chain_label = self.gp.chain.label
        # Cell: ASE Atoms.cell is a Cell object; pull the orthogonal
        # diagonal (NEB inputs in this repo are all orthorhombic; if
        # not, take the cell-vector lengths).
        cell0 = self.images[0].cell.lengths()
        angles0 = self.images[0].cell.angles()

        frames = []
        for i, atoms in enumerate(self.images):
            rc_atoms = []
            for j, ase_atom in enumerate(atoms):
                rc_atoms.append(
                    readcon.Atom(
                        symbol=str(ase_atom.symbol),
                        x=float(ase_atom.position[0]),
                        y=float(ase_atom.position[1]),
                        z=float(ase_atom.position[2]),
                        fixed=[False, False, False],
                        atom_id=int(j),
                        mass=float(ase_atom.mass),
                    )
                )
            frame = readcon.ConFrame(
                cell=[float(c) for c in cell0],
                angles=[float(a) for a in angles0],
                atoms=rc_atoms,
                prebox_header=[
                    "Generated by gpr_optim.neb.GPNEB",
                    f"chain={chain_label}",
                ],
            )
            frame.set_energy(float(atoms.info.get("energy", float("nan"))))
            frame.set_neb_bead(i)
            frame.set_neb_band(0)
            frame.set_string_metadata("generator", f"gpneb:{chain_label}")
            frame.set_string_metadata("potential_type", "metatomic")
            if i == self.max_energy_image:
                frame.set_string_metadata("role", "saddle")
            elif i == 0:
                frame.set_string_metadata("role", "reactant")
            elif i == self.n_images - 1:
                frame.set_string_metadata("role", "product")
            else:
                frame.set_string_metadata("role", "intermediate")
            frames.append(frame)

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        readcon.write_con(str(path), frames)

    def __repr__(self) -> str:
        if np.isfinite(self.barrier_eV):
            return (
                f"GPNEB(n_images={self.n_images}, "
                f"chain={self.gp.chain.label!r}, "
                f"barrier_eV={self.barrier_eV:.4f}, "
                f"oracle_calls={self.oracle_calls}, "
                f"converged={self.converged})"
            )
        return (
            f"GPNEB(n_images={self.n_images}, "
            f"chain={self.gp.chain.label!r}, <not yet run>)"
        )
