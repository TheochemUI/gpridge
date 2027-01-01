# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""GPNEB driver: list-of-images + oracle calculator + a GP.

High-level ASE surface. Step-level prepare/compute/apply lives in
:class:`gpridge.session.GPNEBSession`; this class is a thin facade
that keeps the historical ``GPNEB(...).run()`` API.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Sequence

import numpy as np

from gpridge._observers import ObservableDriver


class GPNEB(ObservableDriver):
    """GP-accelerated NEB chain driver (ASE images + calculator + GP).

    Prefer :class:`~gpridge.session.GPNEBSession` when composing steps
    (interpolate / prepare / compute / apply) or overlaying pyeonclient
    Matter endpoints via ``GPNEBSession.from_matters``.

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
        flag. ``from_endpoints`` still raises ``ValueError`` when an
        explicit ``path_method`` and this flag were both passed and they
        disagree: an IDPP-family name (``"idpp"``, ``"idpp_collective"``,
        ``"sidpp"`` or ``"sidpp_geodesic"``) with ``use_idpp=False``, or
        any other name with ``use_idpp=True``. The constructor takes
        ``images`` as given and searches that band, so ``prepare`` sets
        ``GPNEBConfig.use_idpp`` to ``False`` whatever this argument says.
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
    vibrational_stencil : {"full", "vibrational", "lanczos"}, default "full"
        Coordinates the band index stencil displaces, or ``"lanczos"`` for
        rgsaddle block-Lanczos index certification. ``"full"`` measures
        every Cartesian coordinate. ``"vibrational"`` measures the
        vibrational directions. Forwarded to
        ``GPNEBConfig.vibrational_stencil``.
    logfile : str, os.PathLike, file-like or None
        One line per oracle call. A string or path-like object is a file
        name and ``"-"`` is standard output.
    trajectory : str, os.PathLike, file-like or None
        A file name opens a readcon trajectory with every oracle-evaluated
        geometry, its energy and its forces, which needs the ``readcon``
        package. An object with ``write`` may be passed instead.

    Notes
    -----
    ``model_profile`` is forwarded to the session and then onto
    ``GPNEBConfig``. The Baker-24 board runs pass ``"gprd_zbl"`` and
    ``acquisition="max_variance"``;
    :func:`gpridge.baker_board.production_baker_high_level_kwargs`
    returns those settings as a dictionary.

    Like an ASE optimizer, the driver takes ``logfile`` and ``trajectory``
    and offers :meth:`~gpridge._observers.ObservableDriver.attach`. A step
    is one oracle (true potential) evaluation, because the outer loop runs in
    C++. Every evaluated geometry, energy and force set reaches the log, the
    trajectory and the attached observers::

        with GPNEB(images, oracle=calc, gp=gp, logfile="-",
                   trajectory="oracle.con") as neb:
            neb.attach(lambda: print(neb.last_atoms.get_potential_energy()))
            neb.run(fmax=0.05)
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
        from gpridge.session import GPNEBSession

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
            rg_minmode_dimer=rg_minmode_dimer,
            rgsaddle_library=rgsaddle_library,
            dimer_max_rot_iter=dimer_max_rot_iter,
            dimer_eval_image1=dimer_eval_image1,
            dimer_variance_tau_rel=dimer_variance_tau_rel,
            dimer_variance_tau_abs=dimer_variance_tau_abs,
            dimer_imspe_soft_threshold=dimer_imspe_soft_threshold,
            theta_shift_skip_tol=theta_shift_skip_tol,
            theta_shift_skip_auto=theta_shift_skip_auto,
            vibrational_stencil=vibrational_stencil,
            logfile=logfile,
            trajectory=trajectory,
            init_data=init_data,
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
        self.rg_minmode_dimer = self._session.rg_minmode_dimer
        self.rgsaddle_library = self._session.rgsaddle_library
        self.dimer_max_rot_iter = self._session.dimer_max_rot_iter
        self.dimer_eval_image1 = self._session.dimer_eval_image1
        self.dimer_variance_tau_rel = self._session.dimer_variance_tau_rel
        self.dimer_variance_tau_abs = self._session.dimer_variance_tau_abs
        self.dimer_imspe_soft_threshold = self._session.dimer_imspe_soft_threshold
        self.theta_shift_skip_tol = self._session.theta_shift_skip_tol
        self.theta_shift_skip_auto = self._session.theta_shift_skip_auto
        self.vibrational_stencil = self._session.vibrational_stencil

        self.converged = False
        """True when the band met the force criterion ``fmax``."""
        self.dimer_oracle_calls = 0
        """Oracle calls spent in climbing-image dimer bursts."""
        self.mmf_bursts = 0
        """Number of minimum-mode-following bursts that ran."""
        self.oracle_calls = 0
        """All oracle calls of the run. They cover the endpoints, the initial design,
        the outer iterations and the final validation pass."""
        self.oracle_calls_endpoints = 0
        """Oracle calls that measured the two endpoints."""
        self.oracle_calls_initial = 0
        """Oracle calls of the initial design."""
        self.oracle_calls_outer = 0
        """Oracle calls made by the outer loop. An iteration can measure
        more than one geometry."""
        self.oracle_calls_validation = 0
        """Oracle calls of the post-convergence validation. They re-evaluate the
        band and run the index certificate when it is on, and are not part of
        :attr:`oracle_calls_to_convergence`."""
        self.oracle_calls_to_convergence = 0
        """Oracle calls of the search itself. They cover the endpoints, the initial
        design and the outer iterations, without the validation pass."""
        self.outer_iterations = 0
        """Outer iterations that the run completed."""
        self.max_energy_image = -1
        """Index of the highest-energy image, counting the reactant as 0.
        ``-1`` before the run."""
        self.barrier_eV = float("nan")
        """Forward barrier in eV, the energy of the highest image minus the
        energy of the reactant. ``nan`` before the run."""
        self.reverse_barrier_eV = float("nan")
        """Reverse barrier in eV, the energy of the highest image minus the
        energy of the product. ``nan`` before the run."""
        self.certified = False
        """True when the band index certificate holds."""
        self.index = 0
        """Negative-mode count of the band index certificate."""
        self.n_certificate_calls = 0
        """True oracle evaluations spent by the band index certificate."""
        self.stop_reason = "not_run"
        """Terminal stop reason of the NEB search."""
        self.max_force_history: List[float] = []
        """Largest band force after each outer iteration, in eV/Angstrom."""
        self.elapsed_s = float("nan")
        """Wall-clock time of the C++ search in seconds."""

    @classmethod
    def from_matters(cls, initial, final, n_intermediate: int, **kwargs):
        """Construct from pyeonclient Matter endpoints."""
        from gpridge.session import GPNEBSession

        sess = GPNEBSession.from_matters(initial, final, n_intermediate, **kwargs)
        return cls._from_session(sess)

    @classmethod
    def from_endpoints(cls, reactant, product, n_intermediate: int, **kwargs):
        """Construct from ASE endpoints + C++ path init."""
        from gpridge.session import GPNEBSession

        sess = GPNEBSession.from_endpoints(reactant, product, n_intermediate, **kwargs)
        return cls._from_session(sess)

    @property
    def observers(self):
        """The session's :class:`~gpridge._observers.OracleObservers`."""
        return self._session.observers

    @classmethod
    def _from_session(cls, sess):
        neb = cls(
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
            rg_minmode_dimer=sess.rg_minmode_dimer,
            rgsaddle_library=sess.rgsaddle_library,
            dimer_max_rot_iter=sess.dimer_max_rot_iter,
            dimer_eval_image1=sess.dimer_eval_image1,
            dimer_variance_tau_rel=sess.dimer_variance_tau_rel,
            dimer_variance_tau_abs=sess.dimer_variance_tau_abs,
            dimer_imspe_soft_threshold=sess.dimer_imspe_soft_threshold,
            theta_shift_skip_tol=sess.theta_shift_skip_tol,
            theta_shift_skip_auto=sess.theta_shift_skip_auto,
            vibrational_stencil=sess.vibrational_stencil,
            init_data=sess.init_data,
        )
        # The session opened any log or trajectory; share it, do not reopen.
        neb._session.observers = sess.observers
        return neb

    @property
    def n_images(self) -> int:
        """Number of images, endpoints included."""
        return len(self.images)

    @property
    def n_intermediate(self) -> int:
        """Number of images between the two endpoints."""
        return len(self.images) - 2

    def interpolate(self, method: Optional[str] = None) -> None:
        """C++ path-init step (nanobind free functions).

        ``method=None`` uses ``"idpp"``, or ``"linear"`` when ``use_idpp`` is
        ``False``. An explicit method is the seed even when it disagrees
        with ``use_idpp``. The constructor still rejects that pair when
        both ``path_method`` and ``use_idpp`` were passed.
        """
        self._session.images = self.images
        self._session.use_idpp = bool(self.use_idpp)
        self._session.interpolate(method)

    def _initial_path_matrix(self):
        """Stack image positions as (n_images, 3*n_atoms)."""
        from gpridge.ase_bridge import path_matrix_from_images

        return path_matrix_from_images(self.images)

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
    ):
        """Step: build config + oracle.

        The parameters are those of :meth:`GPNEBSession.prepare
        <gpridge.session.GPNEBSession.prepare>`.
        """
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
        prepared=None,
        apply: bool = True,
        fit_gp: bool = True,
    ) -> bool:
        """Step: run_ocineb and apply results (pyeonclient-style compute).

        ``prepared``, ``apply`` and ``fit_gp`` are described in
        :meth:`GPNEBSession.compute <gpridge.session.GPNEBSession.compute>`,
        and the remaining parameters in
        :meth:`GPNEBSession.prepare <gpridge.session.GPNEBSession.prepare>`.
        Returns whether the band converged.
        """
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
    ) -> bool:
        """Run the GP-NEB outer loop; alias of :meth:`compute`.

        ``fmax`` is the force tolerance of the band in eV/Angstrom and
        ``steps`` the outer-iteration budget. The other parameters are
        described in :meth:`GPNEBSession.prepare
        <gpridge.session.GPNEBSession.prepare>`. ``run`` always uses
        ``run_ocineb``. Returns whether the band converged; the results are
        on :attr:`converged`, :attr:`barrier_eV` and the oracle-count
        attributes.
        """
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
        self.certified = r.certified
        self.index = r.index
        self.n_certificate_calls = r.n_certificate_calls
        self.reverse_barrier_eV = r.reverse_barrier_eV
        self.stop_reason = r.stop_reason
        self.elapsed_s = r.elapsed_s
        self.images = self._session.images

    def write_con(self, path) -> None:
        """Write the relaxed chain as CON frames without evaluating a calculator."""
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
        frames = []
        for i, atoms in enumerate(self.images):
            # ASE copies retain identities and constraints without a calculator.
            # The CON adapter must not buy a force evaluation during export.
            frame = readcon.ConFrame.from_ase(atoms.copy())
            frame.metadata["pbc"] = atoms.pbc.tolist()
            frame.metadata["lattice_vectors"] = atoms.cell.tolist()
            frame.set_energy(float(atoms.info.get("energy", float("nan"))))
            frame.set_neb_bead(i)
            frame.set_neb_band(0)
            frame.set_string_metadata("generator", f"gpneb:{chain_label}")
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
