# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""GPNEB driver: list-of-images + oracle calculator + a GP.

High-level ASE surface. Step-level prepare/compute/apply lives in
:class:`gpr_optim.session.GPNEBSession`; this class is a thin facade
that keeps the historical ``GPNEB(...).run()`` API.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Sequence

import numpy as np

from gpr_optim.baker_board import PUBLICATION_MODEL_PROFILE


class GPNEB:
    """GP-accelerated NEB chain driver (ASE images + calculator + GP).

    Prefer :class:`~gpr_optim.session.GPNEBSession` when composing steps
    (interpolate / prepare / compute / apply) or overlaying pyeonclient
    Matter endpoints via ``GPNEBSession.from_matters``.

    ``model_profile`` is forwarded to the session and then onto
    ``GPNEBConfig``. The default is the Baker production board profile
    ``gprd_zbl``. Pass ``None`` to leave the library default. Acquisition
    stays the historical ``ucb`` default; the recorded board still passes
    :func:`gpr_optim.baker_board.production_baker_high_level_kwargs`.
    """

    def __init__(
        self,
        images: Sequence,
        *,
        oracle,
        gp,
        climb: bool = True,
        spring_constant: float = 5.0,
        seed: int = 42,
        use_idpp: bool = True,
        verbose: bool = True,
        acquisition: str = "ucb",
        model_profile: Any = PUBLICATION_MODEL_PROFILE,
        geometric_spring: bool = False,
        use_sidpp: bool = False,
        sidpp_alpha: float = 0.33,
        use_mmf: bool = False,
        dest_minmode_dimer: bool = False,
        rgsaddle_library: str = "",
        dimer_max_rot_iter: int = 0,
        dimer_eval_image1: bool = True,
        dimer_variance_tau_rel: float = 0.0,
        dimer_variance_tau_abs: float = 0.0,
        dimer_imspe_soft_threshold: float = 0.0,
        theta_shift_skip_tol: float = 0.0,
        theta_shift_skip_auto: bool = False,
    ):
        from gpr_optim.session import GPNEBSession

        self._session = GPNEBSession(
            images,
            oracle=oracle,
            gp=gp,
            climb=climb,
            spring_constant=spring_constant,
            seed=seed,
            use_idpp=use_idpp,
            verbose=verbose,
            acquisition=acquisition,
            model_profile=model_profile,
            geometric_spring=geometric_spring,
            use_sidpp=use_sidpp,
            sidpp_alpha=sidpp_alpha,
            use_mmf=use_mmf,
            dest_minmode_dimer=dest_minmode_dimer,
            rgsaddle_library=rgsaddle_library,
            dimer_max_rot_iter=dimer_max_rot_iter,
            dimer_eval_image1=dimer_eval_image1,
            dimer_variance_tau_rel=dimer_variance_tau_rel,
            dimer_variance_tau_abs=dimer_variance_tau_abs,
            dimer_imspe_soft_threshold=dimer_imspe_soft_threshold,
            theta_shift_skip_tol=theta_shift_skip_tol,
            theta_shift_skip_auto=theta_shift_skip_auto,
        )
        # Public mirrors for back-compat attribute access
        self.images = self._session.images
        self.oracle = oracle
        self.gp = gp
        self.climb = self._session.climb
        self.spring_constant = self._session.spring_constant
        self.seed = self._session.seed
        self.use_idpp = self._session.use_idpp
        self.verbose = self._session.verbose
        self.acquisition = self._session.acquisition
        self.model_profile = self._session.model_profile
        self.geometric_spring = self._session.geometric_spring
        self.use_sidpp = self._session.use_sidpp
        self.sidpp_alpha = self._session.sidpp_alpha
        self.use_mmf = self._session.use_mmf
        self.dest_minmode_dimer = self._session.dest_minmode_dimer
        self.rgsaddle_library = self._session.rgsaddle_library
        self.dimer_max_rot_iter = self._session.dimer_max_rot_iter
        self.dimer_eval_image1 = self._session.dimer_eval_image1
        self.dimer_variance_tau_rel = self._session.dimer_variance_tau_rel
        self.dimer_variance_tau_abs = self._session.dimer_variance_tau_abs
        self.dimer_imspe_soft_threshold = self._session.dimer_imspe_soft_threshold
        self.theta_shift_skip_tol = self._session.theta_shift_skip_tol
        self.theta_shift_skip_auto = self._session.theta_shift_skip_auto

        self.converged = False
        self.dimer_oracle_calls = 0
        self.mmf_bursts = 0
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

    @classmethod
    def from_matters(cls, initial, final, n_intermediate: int, **kwargs):
        """Construct from pyeonclient Matter endpoints."""
        from gpr_optim.session import GPNEBSession

        sess = GPNEBSession.from_matters(initial, final, n_intermediate, **kwargs)
        return cls(
            sess.images,
            oracle=sess.oracle,
            gp=sess.gp,
            climb=sess.climb,
            spring_constant=sess.spring_constant,
            seed=sess.seed,
            use_idpp=sess.use_idpp,
            verbose=sess.verbose,
            acquisition=sess.acquisition,
            model_profile=sess.model_profile,
            geometric_spring=sess.geometric_spring,
            use_sidpp=sess.use_sidpp,
            sidpp_alpha=sess.sidpp_alpha,
            use_mmf=sess.use_mmf,
            dest_minmode_dimer=sess.dest_minmode_dimer,
            rgsaddle_library=sess.rgsaddle_library,
            dimer_max_rot_iter=sess.dimer_max_rot_iter,
            dimer_eval_image1=sess.dimer_eval_image1,
            dimer_variance_tau_rel=sess.dimer_variance_tau_rel,
            dimer_variance_tau_abs=sess.dimer_variance_tau_abs,
            dimer_imspe_soft_threshold=sess.dimer_imspe_soft_threshold,
            theta_shift_skip_tol=sess.theta_shift_skip_tol,
            theta_shift_skip_auto=sess.theta_shift_skip_auto,
        )

    @classmethod
    def from_endpoints(cls, reactant, product, n_intermediate: int, **kwargs):
        """Construct from ASE endpoints + C++ path init."""
        from gpr_optim.session import GPNEBSession

        sess = GPNEBSession.from_endpoints(reactant, product, n_intermediate, **kwargs)
        return cls(
            sess.images,
            oracle=sess.oracle,
            gp=sess.gp,
            climb=sess.climb,
            spring_constant=sess.spring_constant,
            seed=sess.seed,
            use_idpp=sess.use_idpp,
            verbose=sess.verbose,
            acquisition=sess.acquisition,
            model_profile=sess.model_profile,
            geometric_spring=sess.geometric_spring,
            use_sidpp=sess.use_sidpp,
            sidpp_alpha=sess.sidpp_alpha,
            use_mmf=sess.use_mmf,
            dest_minmode_dimer=sess.dest_minmode_dimer,
            rgsaddle_library=sess.rgsaddle_library,
            dimer_max_rot_iter=sess.dimer_max_rot_iter,
            dimer_eval_image1=sess.dimer_eval_image1,
            dimer_variance_tau_rel=sess.dimer_variance_tau_rel,
            dimer_variance_tau_abs=sess.dimer_variance_tau_abs,
            dimer_imspe_soft_threshold=sess.dimer_imspe_soft_threshold,
            theta_shift_skip_tol=sess.theta_shift_skip_tol,
            theta_shift_skip_auto=sess.theta_shift_skip_auto,
        )

    @property
    def n_images(self) -> int:
        return len(self.images)

    @property
    def n_intermediate(self) -> int:
        return len(self.images) - 2

    def interpolate(self, method: str = "idpp") -> None:
        """C++ path-init step (nanobind free functions)."""
        self._session.images = self.images
        self._session.interpolate(method)

    def _initial_path_matrix(self):
        """Stack image positions as (n_images, 3*n_atoms)."""
        from gpr_optim.ase_bridge import path_matrix_from_images

        return path_matrix_from_images(self.images)

    def prepare(
        self,
        fmax: float = 0.05,
        steps: int = 500,
        *,
        max_inner_iter_gp: int = 0,
        inner_conv_tol: float = 1e-3,
        lbfgs_max_move: float = 0.1,
        lbfgs_memory: int = 20,
        band_engine=None,
        lbfgs_inverse_curvature: float = 0.01,
        lbfgs_finite_difference: float = 1e-6,
        lbfgs_auto_scale: bool = True,
        lbfgs_angle_reset: bool = True,
        lbfgs_distance_reset: bool = True,
        oie_hook_reparam: bool = True,
        reparam_period: int = 0,
        reparam_tol: float = -1.0,
        use_ocineb: bool = True,
    ):
        """Step: build config + oracle (see GPNEBSession.prepare)."""
        self._session.images = self.images
        return self._session.prepare(
            fmax,
            steps,
            max_inner_iter_gp=max_inner_iter_gp,
            inner_conv_tol=inner_conv_tol,
            lbfgs_max_move=lbfgs_max_move,
            lbfgs_memory=lbfgs_memory,
            band_engine=band_engine,
            lbfgs_inverse_curvature=lbfgs_inverse_curvature,
            lbfgs_finite_difference=lbfgs_finite_difference,
            lbfgs_auto_scale=lbfgs_auto_scale,
            lbfgs_angle_reset=lbfgs_angle_reset,
            lbfgs_distance_reset=lbfgs_distance_reset,
            oie_hook_reparam=oie_hook_reparam,
            reparam_period=reparam_period,
            reparam_tol=reparam_tol,
            use_ocineb=use_ocineb,
        )

    def compute(
        self,
        fmax: float = 0.05,
        steps: int = 500,
        *,
        max_inner_iter_gp: int = 0,
        inner_conv_tol: float = 1e-3,
        lbfgs_max_move: float = 0.1,
        lbfgs_memory: int = 20,
        band_engine=None,
        lbfgs_inverse_curvature: float = 0.01,
        lbfgs_finite_difference: float = 1e-6,
        lbfgs_auto_scale: bool = True,
        lbfgs_angle_reset: bool = True,
        lbfgs_distance_reset: bool = True,
        oie_hook_reparam: bool = True,
        reparam_period: int = 0,
        reparam_tol: float = -1.0,
        use_ocineb: bool = True,
        prepared=None,
        apply: bool = True,
        fit_gp: bool = True,
    ) -> bool:
        """Step: run_ocineb and apply results (pyeonclient-style compute)."""
        self._session.images = self.images
        ok = self._session.compute(
            fmax=fmax,
            steps=steps,
            prepared=prepared,
            apply=apply,
            fit_gp=fit_gp,
            max_inner_iter_gp=max_inner_iter_gp,
            inner_conv_tol=inner_conv_tol,
            lbfgs_max_move=lbfgs_max_move,
            lbfgs_memory=lbfgs_memory,
            band_engine=band_engine,
            lbfgs_inverse_curvature=lbfgs_inverse_curvature,
            lbfgs_finite_difference=lbfgs_finite_difference,
            lbfgs_auto_scale=lbfgs_auto_scale,
            lbfgs_angle_reset=lbfgs_angle_reset,
            lbfgs_distance_reset=lbfgs_distance_reset,
            oie_hook_reparam=oie_hook_reparam,
            reparam_period=reparam_period,
            reparam_tol=reparam_tol,
            use_ocineb=use_ocineb,
        )
        self._pull_session_result()
        return ok

    def run(
        self,
        fmax: float = 0.05,
        steps: int = 500,
        *,
        max_inner_iter_gp: int = 0,
        inner_conv_tol: float = 1e-3,
        lbfgs_max_move: float = 0.1,
        lbfgs_memory: int = 20,
        band_engine=None,
        lbfgs_inverse_curvature: float = 0.01,
        lbfgs_finite_difference: float = 1e-6,
        lbfgs_auto_scale: bool = True,
        lbfgs_angle_reset: bool = True,
        lbfgs_distance_reset: bool = True,
        oie_hook_reparam: bool = True,
        reparam_period: int = 0,
        reparam_tol: float = -1.0,
    ) -> bool:
        """Run the GP-NEB outer loop; alias of :meth:`compute`."""
        return self.compute(
            fmax=fmax,
            steps=steps,
            max_inner_iter_gp=max_inner_iter_gp,
            inner_conv_tol=inner_conv_tol,
            lbfgs_max_move=lbfgs_max_move,
            lbfgs_memory=lbfgs_memory,
            band_engine=band_engine,
            lbfgs_inverse_curvature=lbfgs_inverse_curvature,
            lbfgs_finite_difference=lbfgs_finite_difference,
            lbfgs_auto_scale=lbfgs_auto_scale,
            lbfgs_angle_reset=lbfgs_angle_reset,
            lbfgs_distance_reset=lbfgs_distance_reset,
            oie_hook_reparam=oie_hook_reparam,
            reparam_period=reparam_period,
            reparam_tol=reparam_tol,
        )

    def _pull_session_result(self) -> None:
        r = self._session.result
        if r is None:
            return
        self.converged = r.converged
        self.barrier_eV = r.barrier_eV
        self.oracle_calls = r.oracle_calls
        self.outer_iterations = r.outer_iterations
        self.max_energy_image = r.max_energy_image
        self.max_force_history = list(r.max_force_history)
        self.oracle_calls_endpoints = r.oracle_calls_endpoints
        self.oracle_calls_initial = r.oracle_calls_initial
        self.oracle_calls_outer = r.oracle_calls_outer
        self.oracle_calls_validation = r.oracle_calls_validation
        self.oracle_calls_to_convergence = r.oracle_calls_to_convergence
        self.dimer_oracle_calls = r.dimer_oracle_calls
        self.mmf_bursts = r.mmf_bursts
        self.elapsed_s = r.elapsed_s
        self.images = self._session.images

    def write_con(self, path) -> None:
        """Write the relaxed chain as multi-frame readcon-spec-v2 .con."""
        try:
            import readcon
        except ImportError as exc:
            raise ImportError(
                "writing NEB chains as .con requires the `readcon` PyPI "
                "package; pip install readcon"
            ) from exc

        if not np.isfinite(self.barrier_eV):
            raise RuntimeError("call .run() / .compute() before write_con()")

        chain_label = self.gp.chain.label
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
