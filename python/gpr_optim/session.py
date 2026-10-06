# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""Step-level GP-NEB compute session (overlay entry for ASE / pyeonclient).

Mirrors the pyeonclient composition pattern::

    prepare (config + oracle + atoms_config)
    compute  (run_ocineb / gp_neb)
    apply    (write path back to images / Matter)

without re-implementing path init in pure Python (that lives in nanobind).

Example (ASE)::

    from gpr_optim.session import GPNEBSession
    from gpr_optim import GaussianProcess, production_baker_high_level_kwargs

    sess = GPNEBSession(images, oracle=calc, gp=gp, **production_baker_high_level_kwargs())
    sess.interpolate("idpp")
    ok = sess.compute(fmax=0.05, steps=500)
    # images updated in place; sess.result holds GPNEBResult / OCINEB accounting

Example (pyeonclient Matter endpoints)::

    from gpr_optim.session import GPNEBSession
    sess = GPNEBSession.from_matters(initial, final, n_intermediate=8,
                                     oracle=calc, gp=gp)
    sess.interpolate("idpp")
    sess.compute(fmax=0.05)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence

import numpy as np

from gpr_optim.ase_bridge import (
    apply_gpneb_result,
    make_atoms_configuration,
    neb_oracle_from_calculator,
    path_matrix_from_images,
)
from gpr_optim.baker_board import (
    PUBLICATION_MODEL_PROFILE,
    resolve_model_profile,
)

_ACQ_ALIASES = {
    "ucb": "UCB",
    "maxvar": "MaxVariance",
    "max-variance": "MaxVariance",
    "max_variance": "MaxVariance",
    "maxforce": "MaxForce",
    "max-force": "MaxForce",
    "max_force": "MaxForce",
    "ts": "ThompsonSampling",
    "thompson": "ThompsonSampling",
    "thompson_sampling": "ThompsonSampling",
    "ei": "ExpectedImprovement",
    "expected_improvement": "ExpectedImprovement",
    "imspe": "IMSPE",
    "tpe": "TPE",
    "psbax": "PSBAX",
}


def map_acquisition(name: str):
    """Map string acquisition name to :class:`AcquisitionType` enum."""
    from gpr_optim._core import AcquisitionType

    key = str(name).strip().lower().replace("-", "_")
    # normalize max_variance style
    key = key.replace("-", "_")
    if key not in _ACQ_ALIASES:
        # try enum name directly
        if hasattr(AcquisitionType, name):
            return getattr(AcquisitionType, name)
        raise ValueError(
            f"unknown acquisition {name!r}; expected one of "
            f"{sorted(set(_ACQ_ALIASES) | set(dir(AcquisitionType)))}"
        )
    return getattr(AcquisitionType, _ACQ_ALIASES[key])


@dataclass
class PreparedGPNEB:
    """Immutable bundle of step inputs for one compute call."""

    oracle: Any
    R_initial: np.ndarray
    R_final: np.ndarray
    n_intermediate: int
    gpneb_config: Any
    ocineb_config: Any
    gp_params: dict
    atoms_config: Any
    use_ocineb: bool = True


@dataclass
class GPNEBSessionResult:
    """Post-compute summary (high-level fields + raw C++ results)."""

    converged: bool
    barrier_eV: float
    oracle_calls: int
    outer_iterations: int
    max_energy_image: int
    max_force_history: List[float] = field(default_factory=list)
    oracle_calls_endpoints: int = 0
    oracle_calls_initial: int = 0
    oracle_calls_outer: int = 0
    oracle_calls_validation: int = 0
    oracle_calls_to_convergence: int = 0
    dimer_oracle_calls: int = 0
    mmf_bursts: int = 0
    elapsed_s: float = float("nan")
    neb_result: Any = None
    oci_result: Any = None


class GPNEBSession:
    """Step-level GP-NEB session: interpolate → prepare → compute → apply.

    Holds ASE images + oracle calculator + shared GaussianProcess.

    ``model_profile`` is copied onto ``GPNEBConfig`` in :meth:`prepare`.
    The default, ``gprd_zbl``, is the profile named by the Baker
    production board configs. Pass ``None`` to leave the library default.
    """

    def __init__(
        self,
        images: Sequence[Any],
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
        # None leaves GPNEBConfig.model_profile at the library default.
        # The default argument is the Baker production board spelling.
        self.model_profile = model_profile
        self.geometric_spring = bool(geometric_spring)
        self.use_sidpp = bool(use_sidpp)
        self.sidpp_alpha = float(sidpp_alpha)
        self.use_mmf = bool(use_mmf)
        self.dest_minmode_dimer = bool(dest_minmode_dimer)
        self.rgsaddle_library = str(rgsaddle_library)
        self.dimer_max_rot_iter = int(dimer_max_rot_iter)
        self.dimer_eval_image1 = bool(dimer_eval_image1)
        self.dimer_variance_tau_rel = float(dimer_variance_tau_rel)
        self.dimer_variance_tau_abs = float(dimer_variance_tau_abs)
        self.dimer_imspe_soft_threshold = float(dimer_imspe_soft_threshold)
        self.theta_shift_skip_tol = float(theta_shift_skip_tol)
        self.theta_shift_skip_auto = bool(theta_shift_skip_auto)

        self.prepared: Optional[PreparedGPNEB] = None
        self.result: Optional[GPNEBSessionResult] = None

    # ---- constructors -------------------------------------------------

    @classmethod
    def from_endpoints(
        cls,
        reactant: Any,
        product: Any,
        n_intermediate: int,
        *,
        oracle,
        gp,
        path_method: str = "idpp",
        **kwargs,
    ) -> "GPNEBSession":
        """ASE endpoints + C++ path init → session."""
        from gpr_optim.ase_bridge import images_from_endpoints

        spring = float(kwargs.get("spring_constant", 5.0))
        alpha = float(kwargs.get("sidpp_alpha", 0.33))
        images = images_from_endpoints(
            reactant,
            product,
            n_intermediate,
            path_method=path_method,
            spring_constant=spring,
            sidpp_alpha=alpha,
        )
        return cls(images, oracle=oracle, gp=gp, **kwargs)

    @classmethod
    def from_matters(
        cls,
        initial: Any,
        final: Any,
        n_intermediate: int,
        *,
        oracle=None,
        gp,
        path_method: str = "idpp",
        calculator=None,
        **kwargs,
    ) -> "GPNEBSession":
        """pyeonclient Matter (or duck-type) endpoints → ASE session.

        *oracle* or *calculator* must evaluate the PES. Prefer an ASE
        Calculator as *oracle*; Matter-bound pots are converted when possible.
        """
        from gpr_optim.pyeon_bridge import images_from_matters

        calc = calculator if calculator is not None else oracle
        images = images_from_matters(
            initial,
            final,
            n_intermediate,
            calculator=calc if hasattr(calc, "get_potential_energy") else None,
            path_method=path_method,
            spring_constant=float(kwargs.get("spring_constant", 5.0)),
            sidpp_alpha=float(kwargs.get("sidpp_alpha", 0.33)),
        )
        if oracle is None:
            if calc is None:
                raise ValueError(
                    "from_matters requires oracle= ASE Calculator or calculator="
                )
            oracle = calc
        if not hasattr(oracle, "get_potential_energy"):
            # Matter potential path: attach via ASE template + calc if possible
            raise TypeError(
                "from_matters currently requires an ASE Calculator as oracle "
                "(e.g. MetatomicCalculator / EMT). Matter-only pots: convert "
                "with pyeonclient ASE bridge first."
            )
        return cls(images, oracle=oracle, gp=gp, **kwargs)

    # ---- path step ----------------------------------------------------

    @property
    def n_images(self) -> int:
        return len(self.images)

    @property
    def n_intermediate(self) -> int:
        return len(self.images) - 2

    def interpolate(self, method: str = "idpp") -> None:
        """C++ path-init step into ``self.images`` (same as GPNEB.interpolate)."""
        from gpr_optim.ase_bridge import images_from_endpoints

        spring = self.spring_constant
        alpha = self.sidpp_alpha
        # Rebuild from current endpoints so interiors match method.
        rebuilt = images_from_endpoints(
            self.images[0],
            self.images[-1],
            self.n_intermediate,
            path_method=method,
            spring_constant=spring,
            sidpp_alpha=alpha,
        )
        for i, atoms in enumerate(rebuilt):
            self.images[i].set_positions(atoms.get_positions())

    def path_matrix(self) -> np.ndarray:
        return path_matrix_from_images(self.images)

    # ---- prepare / compute / apply ------------------------------------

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
    ) -> PreparedGPNEB:
        """Step: build GPNEBConfig, OCINEBConfig, oracle, atoms_config."""
        from gpr_optim._api import default_gpr_parameters
        from gpr_optim._core import GPNEBConfig, NEBMode, OCINEBConfig

        n_atoms = len(self.images[0])
        template = self.images[0].copy()
        oracle_fn = neb_oracle_from_calculator(template, self.oracle, gp=self.gp)

        cfg = GPNEBConfig()
        cfg.mode = NEBMode.GP_OIE
        cfg.conv_tol = float(fmax)
        cfg.max_outer_iter = int(steps)
        cfg.max_inner_iter_gp = int(max_inner_iter_gp)
        cfg.inner_conv_tol = float(inner_conv_tol)
        cfg.lbfgs_max_move = float(lbfgs_max_move)
        cfg.lbfgs_memory = int(lbfgs_memory)
        if band_engine is not None:
            cfg.band_engine = band_engine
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
        cfg.initial_path = self.path_matrix()
        cfg.use_idpp = False
        cfg.use_sidpp = self.use_sidpp
        cfg.sidpp_alpha = self.sidpp_alpha
        cfg.use_geometric_spring = self.geometric_spring
        cfg.n_atoms = n_atoms
        cfg.seed = self.seed
        cfg.verbose = self.verbose
        cfg.theta_shift_skip_tol = self.theta_shift_skip_tol
        cfg.theta_shift_skip_auto = self.theta_shift_skip_auto
        cfg.acquisition = map_acquisition(self.acquisition)
        profile = resolve_model_profile(self.model_profile)
        if profile is not None:
            cfg.model_profile = profile
        cfg.rgsaddle_library = self.rgsaddle_library
        self.gp.chain._apply_to_neb_config(cfg)

        gp_params = default_gpr_parameters()
        ac = make_atoms_configuration(template, gp_params=gp_params)

        oci_cfg = OCINEBConfig()
        oci_cfg.use_mmf = bool(self.use_mmf)
        oci_cfg.dest_minmode_dimer = bool(self.dest_minmode_dimer)
        oci_cfg.force_tolerance = float(fmax)
        oci_cfg.dimer_max_rot_iter = self.dimer_max_rot_iter
        oci_cfg.dimer_eval_image1 = self.dimer_eval_image1
        oci_cfg.dimer_variance_tau_rel = self.dimer_variance_tau_rel
        oci_cfg.dimer_variance_tau_abs = self.dimer_variance_tau_abs
        oci_cfg.dimer_imspe_soft_threshold = self.dimer_imspe_soft_threshold

        R0 = self.images[0].get_positions().reshape(-1).astype(np.float64)
        R1 = self.images[-1].get_positions().reshape(-1).astype(np.float64)

        prepared = PreparedGPNEB(
            oracle=oracle_fn,
            R_initial=R0,
            R_final=R1,
            n_intermediate=self.n_intermediate,
            gpneb_config=cfg,
            ocineb_config=oci_cfg,
            gp_params=gp_params,
            atoms_config=ac,
            use_ocineb=bool(use_ocineb),
        )
        self.prepared = prepared
        return prepared

    def compute(
        self,
        fmax: float = 0.05,
        steps: int = 500,
        *,
        prepared: Optional[PreparedGPNEB] = None,
        apply: bool = True,
        fit_gp: bool = True,
        **prepare_kw,
    ) -> bool:
        """Step: run_ocineb (or gp_neb) then optionally apply to images.

        Returns whether the C++ result reports convergence.
        """
        from gpr_optim._core import gp_neb, run_ocineb

        prep = (
            prepared
            if prepared is not None
            else self.prepare(fmax, steps, **prepare_kw)
        )
        t0 = time.time()
        oci = None
        if prep.use_ocineb:
            oci = run_ocineb(
                prep.oracle,
                prep.R_initial,
                prep.R_final,
                prep.n_intermediate,
                prep.gpneb_config,
                prep.ocineb_config,
                prep.gp_params,
                prep.atoms_config,
            )
            neb_result = oci.neb_result
            dimer_calls = int(oci.dimer_oracle_calls)
            mmf = int(oci.mmf_bursts)
        else:
            neb_result = gp_neb(
                prep.oracle,
                prep.R_initial,
                prep.R_final,
                prep.n_intermediate,
                prep.gpneb_config,
                prep.gp_params,
                prep.atoms_config,
            )
            dimer_calls = 0
            mmf = 0
        elapsed = time.time() - t0

        summary = GPNEBSessionResult(
            converged=bool(neb_result.converged),
            barrier_eV=float(neb_result.barrier_energy),
            oracle_calls=int(neb_result.oracle_calls),
            outer_iterations=int(neb_result.outer_iterations),
            max_energy_image=int(neb_result.max_energy_image),
            max_force_history=list(neb_result.max_force_history),
            oracle_calls_endpoints=int(
                getattr(neb_result, "oracle_calls_endpoints", 0)
            ),
            oracle_calls_initial=int(getattr(neb_result, "oracle_calls_initial", 0)),
            oracle_calls_outer=int(getattr(neb_result, "oracle_calls_outer", 0)),
            oracle_calls_validation=int(
                getattr(neb_result, "oracle_calls_validation", 0)
            ),
            oracle_calls_to_convergence=int(
                getattr(neb_result, "oracle_calls_to_convergence", 0)
            ),
            dimer_oracle_calls=dimer_calls,
            mmf_bursts=mmf,
            elapsed_s=elapsed,
            neb_result=neb_result,
            oci_result=oci,
        )
        self.result = summary
        if apply:
            self.apply(neb_result)
        if fit_gp and self.gp is not None and getattr(self.gp, "n_observations", 0) > 0:
            self.gp.fit()
        return summary.converged

    def apply(self, neb_result: Any = None) -> None:
        """Step: write GPNEBResult into ``self.images``."""
        res = neb_result
        if res is None:
            if self.result is None or self.result.neb_result is None:
                raise RuntimeError("apply() needs a compute() result")
            res = self.result.neb_result
        apply_gpneb_result(self.images, res)

    def run(self, fmax: float = 0.05, steps: int = 500, **kw) -> bool:
        """Convenience: prepare + compute + apply (GPNEB.run parity)."""
        return self.compute(fmax=fmax, steps=steps, apply=True, **kw)

    def to_gpneb(self):
        """Materialize a high-level :class:`~gpr_optim.neb.GPNEB` sharing state."""
        from gpr_optim.neb import GPNEB

        neb = GPNEB(
            self.images,
            oracle=self.oracle,
            gp=self.gp,
            climb=self.climb,
            spring_constant=self.spring_constant,
            seed=self.seed,
            use_idpp=self.use_idpp,
            verbose=self.verbose,
            acquisition=self.acquisition,
            model_profile=self.model_profile,
            geometric_spring=self.geometric_spring,
            use_sidpp=self.use_sidpp,
            sidpp_alpha=self.sidpp_alpha,
            use_mmf=self.use_mmf,
            dest_minmode_dimer=self.dest_minmode_dimer,
            rgsaddle_library=self.rgsaddle_library,
            dimer_max_rot_iter=self.dimer_max_rot_iter,
            dimer_eval_image1=self.dimer_eval_image1,
            dimer_variance_tau_rel=self.dimer_variance_tau_rel,
            dimer_variance_tau_abs=self.dimer_variance_tau_abs,
            dimer_imspe_soft_threshold=self.dimer_imspe_soft_threshold,
            theta_shift_skip_tol=self.theta_shift_skip_tol,
            theta_shift_skip_auto=self.theta_shift_skip_auto,
        )
        if self.result is not None:
            r = self.result
            neb.converged = r.converged
            neb.barrier_eV = r.barrier_eV
            neb.oracle_calls = r.oracle_calls
            neb.outer_iterations = r.outer_iterations
            neb.max_energy_image = r.max_energy_image
            neb.max_force_history = list(r.max_force_history)
            neb.oracle_calls_endpoints = r.oracle_calls_endpoints
            neb.oracle_calls_initial = r.oracle_calls_initial
            neb.oracle_calls_outer = r.oracle_calls_outer
            neb.oracle_calls_validation = r.oracle_calls_validation
            neb.oracle_calls_to_convergence = r.oracle_calls_to_convergence
            neb.dimer_oracle_calls = r.dimer_oracle_calls
            neb.mmf_bursts = r.mmf_bursts
            neb.elapsed_s = r.elapsed_s
        return neb


__all__ = [
    "map_acquisition",
    "PreparedGPNEB",
    "GPNEBSessionResult",
    "GPNEBSession",
]
