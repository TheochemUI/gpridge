# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Step-level GP-NEB compute session (overlay entry for ASE / pyeonclient).

Mirrors the pyeonclient composition pattern::

    prepare (config + oracle + atoms_config)
    compute  (run_ocineb / gp_neb)
    apply    (write path back to images / Matter)

without re-implementing path init in pure Python (that lives in nanobind).

Example (ASE)::

    from gpridge.session import GPNEBSession
    from gpridge import GaussianProcess, production_baker_high_level_kwargs

    sess = GPNEBSession(images, oracle=calc, gp=gp, **production_baker_high_level_kwargs())
    sess.interpolate("idpp")
    ok = sess.compute(fmax=0.05, steps=500)
    # images updated in place; sess.result holds GPNEBResult / OCINEB accounting

Example (pyeonclient Matter endpoints)::

    from gpridge.session import GPNEBSession
    sess = GPNEBSession.from_matters(initial, final, n_intermediate=8,
                                     oracle=calc, gp=gp, path_method="idpp")
    sess.compute(fmax=0.05)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence

import numpy as np

from gpridge._observers import ObservableDriver
from gpridge.ase_bridge import (
    apply_gpneb_result,
    make_atoms_configuration,
    neb_oracle_from_calculator,
    path_matrix_from_images,
)
from gpridge.baker_board import (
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
    from gpridge._core import AcquisitionType

    key = str(name).strip().lower().replace("-", "_")
    if key in _ACQ_ALIASES:
        return getattr(AcquisitionType, _ACQ_ALIASES[key])
    for member_name in dir(AcquisitionType):
        member = getattr(AcquisitionType, member_name)
        if (
            isinstance(member, AcquisitionType)
            and member_name.lower().replace("-", "_") == key
        ):
            return member
    known = sorted(
        set(_ACQ_ALIASES)
        | {
            member_name
            for member_name in dir(AcquisitionType)
            if isinstance(getattr(AcquisitionType, member_name), AcquisitionType)
        }
    )
    raise ValueError(f"unknown acquisition {name!r}; expected one of {known}")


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


_IDPP_FAMILY = frozenset(
    {
        "idpp",
        "idpp_collective",
        "collective_idpp",
        "s_idpp",
        "sidpp",
        "sidpp_geodesic",
        "geodesic_sidpp",
        "geodesic",
    }
)


def _explicit_use_idpp(kwargs: dict[str, Any]) -> Optional[bool]:
    """``use_idpp`` when the caller passed it, otherwise ``None``.

    A missing key is not the constructor default. ``from_endpoints`` and
    ``from_matters`` use that distinction so an explicit ``path_method`` is
    not rejected for disagreeing with a flag the caller never set.
    """
    if "use_idpp" not in kwargs:
        return None
    return bool(kwargs["use_idpp"])


def _seed_path_method(path_method: Optional[str], use_idpp: Optional[bool]) -> str:
    """The path method that seeds a band.

    An omitted ``path_method`` follows ``use_idpp``: ``"idpp"`` when the flag
    is true, ``"linear"`` when it is false or was never set. An explicit path
    method is the seed by itself, so ``path_method="idpp"`` does not also
    need ``use_idpp=True``. It conflicts with an explicit flag only when the
    two disagree: an IDPP-family method with ``use_idpp=False``, or any other
    method with ``use_idpp=True``.
    """
    if path_method is None:
        return "idpp" if use_idpp else "linear"
    name = str(path_method).strip().lower().replace("-", "_") or "idpp"
    if use_idpp is None:
        return path_method
    idpp = name in _IDPP_FAMILY
    if use_idpp and not idpp:
        raise ValueError(
            f"path_method={path_method!r} is not an IDPP-family seed but "
            "use_idpp=True; drop use_idpp=True or choose an IDPP path_method"
        )
    if not use_idpp and idpp:
        raise ValueError(
            f"path_method={path_method!r} is an IDPP-family seed but "
            "use_idpp=False; drop use_idpp=False or choose path_method='linear'"
        )
    return path_method


def _band_fixed_mask(images, path: np.ndarray) -> np.ndarray:
    from gpridge.integrations import GeometryError, fixed_mask_from_constraints

    n_atoms = len(images[0])
    try:
        masks = [
            fixed_mask_from_constraints(getattr(image, "constraints", ()), n_atoms)
            for image in images
        ]
    except GeometryError as error:
        raise ValueError(str(error)) from error
    fixed = masks[0]
    if any(not np.array_equal(mask, fixed) for mask in masks[1:]):
        raise ValueError("every NEB image must have the same FixAtoms constraint")
    if fixed.all():
        raise ValueError("NEB requires at least one moving atom")
    positions = path.reshape(len(images), n_atoms, 3)[:, fixed]
    if not np.allclose(positions, positions[0], rtol=0.0, atol=1e-12):
        raise ValueError("positions of fixed atoms must match in every NEB image")
    return fixed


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
    certified: bool = False
    index: int = 0
    n_certificate_calls: int = 0
    reverse_barrier_eV: float = float("nan")
    stop_reason: str = "unspecified"
    elapsed_s: float = float("nan")
    neb_result: Any = None
    oci_result: Any = None


class GPNEBSession(ObservableDriver):
    """Step-level GP-NEB session: interpolate → prepare → compute → apply.

    Holds ASE images + oracle calculator + shared GaussianProcess.

    Parameters
    ----------
    images : sequence of ase.Atoms
        Reactant, intermediate images and product, at least three images
        with the same atoms in the same order. The search starts from the
        geometries in ``images``, so fill the intermediate images first
        with :meth:`interpolate` or build the list with
        :meth:`from_endpoints`. The relaxed band is written back into these
        objects.
    oracle : ase.calculators.calculator.Calculator
        Provider of the true energy (eV) and forces (eV/Angstrom).
    gp : gpridge.gp.GaussianProcess
        Shared surrogate. It holds the observations after the run, so it can
        be passed on to a :class:`~gpridge.dimer.GPDimer`.
    climb : bool, default True
        Let the highest image climb to the saddle point
        (``GPNEBConfig.climbing_image``).
    spring_constant : float, default 5.0
        NEB spring constant in eV/Angstrom^2.
    seed : int, default 42
        Random seed of the search.
    use_idpp : bool, default False
        Lets the session seed the band with an IDPP-family path. It applies
        where the session builds the interior images: :meth:`interpolate`
        and ``from_endpoints`` or ``from_matters`` without an explicit
        ``method`` or ``path_method`` use ``"idpp"`` when it is ``True`` and
        ``"linear"`` when it is ``False``. :meth:`interpolate` with an
        explicit method uses that method even when it disagrees with this
        flag. ``from_endpoints`` and ``from_matters`` still raise
        ``ValueError`` when an explicit ``path_method`` and this flag were
        both passed and they disagree: an IDPP-family name (``"idpp"``,
        ``"idpp_collective"``, ``"sidpp"`` or ``"sidpp_geodesic"``) with
        ``use_idpp=False``, or any other name with ``use_idpp=True``. The
        constructor takes ``images`` as given and searches that band, so
        ``prepare`` sets ``GPNEBConfig.use_idpp`` to ``False`` whatever
        this argument says.
    verbose : bool, default True
        Write the C++ progress report to standard error.
    acquisition : str, default "tpe"
        Rule that picks the next image to measure: ``"ucb"``,
        ``"max_variance"``, ``"max_force"``, ``"thompson_sampling"``,
        ``"expected_improvement"``, ``"imspe"``, ``"tpe"`` or ``"psbax"``.
        Short forms such as ``"maxvar"``, ``"ts"`` and ``"ei"`` and the names
        of the ``AcquisitionType`` members (``"PriorityCascade"`` among
        them) are accepted, and an unknown name raises ``ValueError``.
    model_profile : str or GPModelProfile or None
        GP model profile copied onto ``GPNEBConfig``. ``None`` keeps the
        library profile. Strings are ``"gprd_zbl"``, ``"chemgp"`` and
        ``"extended"``.
    vibrational_stencil : {"full", "vibrational", "lanczos"}, default "full"
        Coordinates the true-oracle Hessian stencil displaces. ``"full"``
        measures every Cartesian coordinate and the resolution includes the
        rigid columns. ``"vibrational"`` displaces only the vibrational
        directions and can call a borderline mode resolved where ``"full"``
        calls it unresolved.
    geometric_spring : bool, default False
        Use the geometric (cubic-potential) spring, which keeps dense bands
        from developing a stiff-spring instability
        (``GPNEBConfig.use_geometric_spring``).
    use_sidpp : bool, default True
        Forwarded to ``GPNEBConfig.use_sidpp``, the sequential-IDPP flag of
        the C++ path initialisation.
    sidpp_alpha : float, default 0.33
        Blend parameter of the sequential-IDPP path. It is used by
        :meth:`interpolate` and :meth:`from_endpoints` for the ``"sidpp"``
        path methods and forwarded to ``GPNEBConfig.sidpp_alpha``.
    use_mmf : bool, default False
        Run a minimum-mode-following dimer burst on the climbing image
        (``OCINEBConfig.use_mmf``, the master switch of the ``dimer_*``
        options below).
    rg_minmode_dimer : bool, default False
        Use the RgMinMode dimer for the climbing-image burst instead of
        ``AtomicDimer`` (``OCINEBConfig.rg_minmode_dimer``).
    rgsaddle_library : str, default ""
        Selection for the index test after convergence
        (``GPNEBConfig.rgsaddle_library``). Non-empty text turns the test
        on. The linked librgsaddle runs it. The empty string leaves the
        test off.
    dimer_max_rot_iter : int, default 0
        Passed to ``OCINEBConfig.dimer_max_rot_iter``, the number of
        surrogate rotations per dimer translation in a climbing-image burst.
        The C++ default is 10.
    dimer_eval_image1 : bool, default True
        Evaluate the forward dimer image with the oracle at each dimer
        phase (``OCINEBConfig.dimer_eval_image1``).
    dimer_variance_tau_rel : float, default 0.0
        Relative variance gate for dimer oracle calls. When positive, a
        dimer phase whose candidate has a posterior variance below this
        fraction of the GP signal variance uses the GP mean instead of an
        oracle call. Zero disables it.
    dimer_variance_tau_abs : float, default 0.0
        Absolute variance gate in eV^2. It takes precedence over
        ``dimer_variance_tau_rel`` when positive.
    dimer_imspe_soft_threshold : float, default 0.0
        Soft gate on the IMSPE score of a dimer candidate; a score below it
        suppresses the oracle call. Zero disables it.
    theta_shift_skip_tol : float, default 0.0
        Skip the hyperparameter optimisation when the scale-free MAP
        stationarity measure at the current parameters is below this
        tolerance. Zero disables the gate.
    theta_shift_skip_auto : bool, default False
        Use the GP optimiser's displacement tolerance as the stationarity
        threshold.
    logfile : str, os.PathLike, file-like or None
        One line per oracle call. A string or path-like object is a file
        name and ``"-"`` is standard output.
    trajectory : str, os.PathLike, file-like or None
        A file name opens a readcon trajectory with every oracle-evaluated
        geometry, its energy and its forces, which needs the ``readcon``
        package. An object with ``write`` may be passed instead.

    Notes
    -----
    ``model_profile`` is copied onto ``GPNEBConfig`` in :meth:`prepare`.
    The Baker-24 board configurations use ``"gprd_zbl"``.

    ``logfile``, ``trajectory`` and
    :meth:`~gpridge._observers.ObservableDriver.attach` follow ASE optimizers,
    with one step per oracle (true potential) call; see
    :mod:`gpridge._observers`.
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
        use_idpp: bool = False,
        verbose: bool = True,
        acquisition: str = "tpe",
        model_profile: Any = None,
        geometric_spring: bool = False,
        use_sidpp: bool = True,
        sidpp_alpha: float = 0.33,
        use_mmf: bool = False,
        rg_minmode_dimer: bool = False,
        rgsaddle_library: str = "",
        dimer_max_rot_iter: int = 0,
        dimer_eval_image1: bool = True,
        dimer_variance_tau_rel: float = 0.0,
        dimer_variance_tau_abs: float = 0.0,
        dimer_imspe_soft_threshold: float = 0.0,
        theta_shift_skip_tol: float = 0.0,
        theta_shift_skip_auto: bool = False,
        vibrational_stencil: str = "full",
        logfile: Any = None,
        trajectory: Any = None,
        init_data=None,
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
        self.init_data = init_data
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
        self.rg_minmode_dimer = bool(rg_minmode_dimer)
        self.rgsaddle_library = str(rgsaddle_library)
        self.dimer_max_rot_iter = int(dimer_max_rot_iter)
        self.dimer_eval_image1 = bool(dimer_eval_image1)
        self.dimer_variance_tau_rel = float(dimer_variance_tau_rel)
        self.dimer_variance_tau_abs = float(dimer_variance_tau_abs)
        self.dimer_imspe_soft_threshold = float(dimer_imspe_soft_threshold)
        self.theta_shift_skip_tol = float(theta_shift_skip_tol)
        self.theta_shift_skip_auto = bool(theta_shift_skip_auto)
        self.vibrational_stencil = str(vibrational_stencil).lower()
        if self.vibrational_stencil not in ("full", "vibrational", "lanczos"):
            raise ValueError(
                "vibrational_stencil must be full, vibrational, or lanczos"
            )

        self.prepared: Optional[PreparedGPNEB] = None
        self.result: Optional[GPNEBSessionResult] = None
        self._init_observers("GPNEB", logfile, trajectory)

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
        path_method: Optional[str] = None,
        **kwargs,
    ) -> "GPNEBSession":
        """ASE endpoints + C++ path init → session.

        ``path_method=None`` seeds with ``"idpp"`` when ``use_idpp=True`` is
        among *kwargs*, and with ``"linear"`` otherwise. An explicit
        ``path_method`` is the seed by itself.
        """
        from gpridge.ase_bridge import images_from_endpoints

        path_method = _seed_path_method(path_method, _explicit_use_idpp(kwargs))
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
        path_method: Optional[str] = None,
        calculator=None,
        **kwargs,
    ) -> "GPNEBSession":
        """pyeonclient Matter (or duck-type) endpoints → ASE session.

        ``path_method=None`` follows ``use_idpp`` as in :meth:`from_endpoints`.

        *oracle* or *calculator* must evaluate the PES. Prefer an ASE
        Calculator as *oracle*; Matter-bound pots are converted when possible.
        """
        from gpridge.pyeon_bridge import images_from_matters

        path_method = _seed_path_method(path_method, _explicit_use_idpp(kwargs))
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
        """Number of images, endpoints included."""
        return len(self.images)

    @property
    def n_intermediate(self) -> int:
        """Number of images between the two endpoints."""
        return len(self.images) - 2

    def interpolate(self, method: Optional[str] = None) -> None:
        """C++ path-init step into ``self.images`` (same as GPNEB.interpolate).

        ``method=None`` uses ``"idpp"``, or ``"linear"`` when ``use_idpp`` is
        ``False``. An explicit method is the seed even when it disagrees
        with ``use_idpp``. ``from_endpoints`` still rejects that pair when
        both were passed to the constructor.
        """
        from gpridge.ase_bridge import images_from_endpoints

        method = _seed_path_method(
            method, None if method is not None else self.use_idpp
        )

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
        """Positions of all images, shape ``(n_images, 3 * n_atoms)``."""
        return path_matrix_from_images(self.images)

    # ---- prepare / compute / apply ------------------------------------

    def prepare(
        self,
        fmax: float = 0.05,
        steps: int = 200,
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
        """Step: build GPNEBConfig, OCINEBConfig, oracle, atoms_config.

        Parameters
        ----------
        fmax : float, default 0.05
            Force tolerance of the band in eV/Angstrom
            (``GPNEBConfig.conv_tol``).
        steps : int, default 200
            Outer-iteration budget (``GPNEBConfig.max_outer_iter``).
        max_inner_iter_gp : int, default 0
            Cap on the inner relaxation on the surrogate. Zero or less stops
            on the inner tolerance only; a positive value adds an explicit
            iteration cap.
        inner_conv_tol : float, default 1e-3
            Force tolerance of the inner surrogate relaxation in
            eV/Angstrom. The C++ default is 0.05.
        lbfgs_max_move : float, default 0.1
            Largest Cartesian displacement of one atom in one band L-BFGS
            step, in Angstrom. Values above 0.2 trigger a one-time
            warning from the C++ side.
        lbfgs_memory : int, default 20
            Number of stored L-BFGS correction pairs.
        band_engine : BandEngineKind or None
            Inner band stepper. ``None`` keeps the library default
            (``RgLbfgs``). ``InternalLbfgs`` is the parity harness.
        lbfgs_inverse_curvature : float, default 0.01
            Initial inverse-Hessian scale of the band L-BFGS.
        lbfgs_finite_difference : float, default 1e-6
            Step of the curvature probe used by ``lbfgs_auto_scale``.
        lbfgs_auto_scale : bool, default True
            Scale the initial inverse Hessian from a curvature probe.
        lbfgs_angle_reset : bool, default True
            Discard the L-BFGS history and take a scaled force step when
            the quasi-Newton step points more than 90 degrees away from the
            force.
        lbfgs_distance_reset : bool, default True
            Discard the L-BFGS history and take a scaled force step when
            the quasi-Newton step would move an atom by ``lbfgs_max_move`` or
            more.
        oie_hook_reparam : bool, default True
            Redistribute the band after retained local path motions when the
            redistributed band already has oracle support.
        reparam_period : int, default 0
            Legacy periodic reparametrisation control. The search
            reparametrises only after a retained hook motion changes the band.
        reparam_tol : float, default -1.0
            Legacy spacing trigger, kept for callers that set it.
        use_ocineb : bool, default True
            Run the search through ``run_ocineb``, which adds the optional
            climbing-image dimer burst. ``False`` calls ``gp_neb`` directly.

        Returns
        -------
        PreparedGPNEB
            The oracle, endpoints and configurations that :meth:`compute`
            hands to the C++ search. The object is also stored as
            ``self.prepared``.
        """
        from gpridge._api import default_gpr_parameters
        from gpridge._core import (
            GPNEBConfig,
            NEBMode,
            OCINEBConfig,
            VibrationalStencil,
            canonical_dimer_parameters,
        )

        n_atoms = len(self.images[0])
        template = self.images[0].copy()
        oracle_fn = neb_oracle_from_calculator(
            template, self.oracle, gp=self.gp, observers=self.observers
        )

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
        initial_path = self.path_matrix()
        fixed = _band_fixed_mask(self.images, initial_path)
        cfg.initial_path = initial_path
        if fixed.any():
            cfg.moving_atoms = (~fixed).tolist()
        cfg.use_idpp = False
        cfg.use_sidpp = self.use_sidpp
        cfg.sidpp_alpha = self.sidpp_alpha
        cfg.use_geometric_spring = self.geometric_spring
        cfg.n_atoms = n_atoms
        cfg.seed = self.seed
        cfg.verbose = self.verbose
        cfg.theta_shift_skip_tol = self.theta_shift_skip_tol
        cfg.theta_shift_skip_auto = self.theta_shift_skip_auto
        cfg.vibrational_stencil = {
            "full": VibrationalStencil.Full,
            "vibrational": VibrationalStencil.Vibrational,
            "lanczos": VibrationalStencil.Lanczos,
        }[self.vibrational_stencil]
        cfg.acquisition = map_acquisition(self.acquisition)
        profile = resolve_model_profile(self.model_profile)
        if profile is not None:
            cfg.model_profile = profile
        cfg.rgsaddle_library = self.rgsaddle_library
        self.gp.chain._apply_to_neb_config(cfg)

        gp_params = default_gpr_parameters()
        if fixed.any():
            # Frozen neighbors still provide the moving atoms' distance features.
            gp_params["actdist_fro"] = canonical_dimer_parameters(0)["actdist_fro"]
        ac = make_atoms_configuration(
            template, gp_params=gp_params, frozen_indices=np.flatnonzero(fixed)
        )

        oci_cfg = OCINEBConfig()
        oci_cfg.use_mmf = bool(self.use_mmf)
        oci_cfg.rg_minmode_dimer = bool(self.rg_minmode_dimer)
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
        steps: int = 200,
        *,
        prepared: Optional[PreparedGPNEB] = None,
        apply: bool = True,
        fit_gp: bool = True,
        **prepare_kw,
    ) -> bool:
        """Step: run_ocineb (or gp_neb) then optionally apply to images.

        Parameters
        ----------
        fmax, steps
            As in :meth:`prepare`.
        prepared : PreparedGPNEB, optional
            Result of an earlier :meth:`prepare`. When omitted, ``compute``
            calls :meth:`prepare` with ``fmax``, ``steps`` and
            ``prepare_kw``.
        apply : bool, default True
            Write the relaxed band into ``images``.
        fit_gp : bool, default True
            Refit the shared GP on its observations after the search.
        **prepare_kw
            Further keyword arguments of :meth:`prepare`.

        Returns
        -------
        bool
            Whether the C++ result reports convergence. The summary is stored
            as ``self.result``.
        """
        from gpridge._core import gp_neb, run_ocineb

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
                gp=self.gp,
                init_data=self.init_data,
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
                gp=self.gp,
                init_data=self.init_data,
            )
            dimer_calls = 0
            mmf = 0
        elapsed = time.time() - t0

        _stop_names = {
            0: "unspecified",
            1: "converged",
            2: "iteration_budget",
            3: "wall_clock_limit",
        }
        stop_val = getattr(neb_result, "stop_reason", 0)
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
            certified=bool(getattr(neb_result, "certified", False)),
            index=int(getattr(neb_result, "index", 0)),
            n_certificate_calls=int(getattr(neb_result, "n_certificate_calls", 0)),
            reverse_barrier_eV=float(
                getattr(neb_result, "reverse_barrier_energy", float("nan"))
            ),
            stop_reason=_stop_names.get(int(stop_val), "unspecified"),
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

    def run(self, fmax: float = 0.05, steps: int = 200, **kw) -> bool:
        """Run :meth:`prepare`, :meth:`compute` and :meth:`apply` in one call.

        ``fmax`` and ``steps`` are the force tolerance in eV/Angstrom and the
        outer-iteration budget. ``**kw`` takes the keyword arguments of
        :meth:`prepare`. Returns whether the band converged.
        """
        return self.compute(fmax=fmax, steps=steps, apply=True, **kw)

    def to_gpneb(self):
        """Materialize a high-level :class:`~gpridge.neb.GPNEB` sharing state."""
        from gpridge.neb import GPNEB

        neb = GPNEB._from_session(self)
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
            neb.certified = r.certified
            neb.index = r.index
            neb.n_certificate_calls = r.n_certificate_calls
            neb.reverse_barrier_eV = r.reverse_barrier_eV
            neb.stop_reason = r.stop_reason
            neb.elapsed_s = r.elapsed_s
        return neb


__all__ = [
    "map_acquisition",
    "PreparedGPNEB",
    "GPNEBSessionResult",
    "GPNEBSession",
]
