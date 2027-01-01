# SPDX-License-Identifier: MIT
# See LICENSE for details.

"""Band between two endpoints of an extended system with fixed atoms.

:class:`GPLocalBand` runs ``NEBMode.GP_LOCAL``: the band relaxes on a
pair-additive spline baseline of the whole system plus a Gaussian-process
residual over the atoms that carry the path motion, and one image is
measured on the true potential per round. The mode needs no model setup
and stops when every image meets the force criterion on measured forces.

The band holds the moving atoms only. Atoms fixed in both endpoints stay
where the reactant has them; they pin the frame and enter the pair model.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np

_NORMS = ("l2", "linf", "max_force_on_atom")


class GPLocalBand:
    """Periodic band with fixed atoms, relaxed with the local band mode.

    Parameters
    ----------
    reactant, product:
        ASE ``Atoms`` with the same atoms in the same order and the same
        cell. An atom is held fixed when a ``FixAtoms`` constraint holds it
        in both endpoints.
    calculator:
        ASE calculator of the true potential (the oracle).
    n_images:
        Number of images between the endpoints. ``None`` selects
        :func:`gpridge._core.periodic_band_defaults`.
    spring_constant:
        Spring constant in eV/A^2; the springs are uniform. ``None``
        selects the shared default.
    climb:
        Let the highest image climb to the saddle. ``None`` selects the
        shared default.
    max_move:
        Largest displacement of an atom in one band step, in A. ``None``
        selects the shared default.
    initial:
        ``"linear"`` interpolates between the endpoints; ``"idpp"`` and
        ``"sidpp"`` start from the image-dependent pair potential path.
    seed:
        Random seed of the search. ``None`` selects the shared default.
    verbose:
        Write the C++ progress report to standard error. ``None`` selects
        the shared default, which is off.
    periodic:
        Apply the minimum image in the band and in every geometry handed
        to the calculator. ``True`` images every nonzero row of the
        endpoints' cell. ``False`` images none. ``None`` follows the
        endpoints' ``pbc`` one axis at a time: an open axis is a zero row
        of the cell the band passes on, and the calculator keeps that
        axis open. :meth:`from_con` reads ``.con`` endpoints with
        readcon, which keeps the file's cell, periodicity and fixed atoms;
        ASE's eOn reader leaves ``pbc`` False for the same file.
    options:
        Further ``GPNEBConfig`` fields by name, for example
        ``gp_local_pair_cutoff``.
    """

    def __init__(
        self,
        reactant: Any,
        product: Any,
        calculator: Any,
        *,
        n_images: Optional[int] = None,
        spring_constant: Optional[float] = None,
        climb: Optional[bool] = None,
        max_move: Optional[float] = None,
        initial: str = "linear",
        periodic: Optional[bool] = None,
        seed: Optional[int] = None,
        verbose: Optional[bool] = None,
        **options: Any,
    ) -> None:
        defaults = _periodic_defaults()
        if n_images is None:
            n_images = defaults.n_images
        if spring_constant is None:
            spring_constant = defaults.spring_constant
        if climb is None:
            climb = defaults.climb
        if max_move is None:
            max_move = defaults.max_move
        if seed is None:
            seed = defaults.seed
        if verbose is None:
            verbose = defaults.verbose
        if len(reactant) != len(product):
            raise ValueError("reactant and product hold different atom counts")
        numbers = np.asarray(reactant.get_atomic_numbers())
        if not np.array_equal(numbers, product.get_atomic_numbers()):
            raise ValueError("reactant and product order their atoms differently")
        if not np.allclose(reactant.cell.array, product.cell.array):
            raise ValueError("reactant and product have different cells")
        if initial not in ("linear", "idpp", "sidpp"):
            raise ValueError("initial must be linear, idpp or sidpp")
        if n_images < 1:
            raise ValueError("n_images must be at least 1")

        from gpridge.integrations import GeometryError, fixed_mask_from_constraints

        try:
            fixed = fixed_mask_from_constraints(
                getattr(reactant, "constraints", ()) or (), len(reactant)
            ) & fixed_mask_from_constraints(
                getattr(product, "constraints", ()) or (), len(product)
            )
        except GeometryError as error:
            raise ValueError(str(error)) from error
        self._moving = np.flatnonzero(~fixed)
        if self._moving.size == 0:
            raise ValueError("every atom is fixed in both endpoints")
        self._frozen = np.flatnonzero(fixed)
        if not np.allclose(
            reactant.get_positions()[fixed],
            product.get_positions()[fixed],
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError("positions of fixed atoms must match at both endpoints")
        self._template = reactant.copy()
        self._product = product.copy()
        self._numbers = numbers
        self.calculator = calculator
        self.n_images = int(n_images)
        self.spring_constant = float(spring_constant)
        self.climb = bool(climb)
        self.max_move = float(max_move)
        self.initial = initial
        cell_array = np.asarray(reactant.cell.array, dtype=np.float64)
        nonzero_rows = np.any(cell_array != 0.0, axis=1)
        if periodic is None:
            reactant_pbc = np.asarray(reactant.pbc, dtype=bool).reshape(-1)
            product_pbc = np.asarray(product.pbc, dtype=bool).reshape(-1)
            if reactant_pbc.shape != (3,) or product_pbc.shape != (3,):
                raise ValueError("pbc has three flags")
            if not np.array_equal(reactant_pbc, product_pbc):
                raise ValueError("reactant and product have different periodicities")
            axes = reactant_pbc.copy()
            if bool(axes.any()) and not bool(np.all(nonzero_rows[axes])):
                raise ValueError(
                    "a periodic band needs a nonzero cell row on every periodic axis"
                )
        elif bool(periodic):
            if not bool(nonzero_rows.any()):
                raise ValueError("a periodic band needs a nonzero cell")
            axes = nonzero_rows.copy()
        else:
            axes = np.zeros(3, dtype=bool)
        # A nonzero row is periodic and a zero row is open. The flag is
        # kept per axis; collapsing it would image an open row.
        self._periodic_axes = np.array(axes, dtype=bool, copy=True)
        self.periodic = bool(axes.any())
        # The calculator sees the same boundary conditions as the band.
        # All-periodic and all-open keep the single flag they had.
        if bool(axes.all()) or not self.periodic:
            self._template.pbc = self.periodic
            self._product.pbc = self.periodic
        else:
            self._template.pbc = axes.copy()
            self._product.pbc = axes.copy()
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.options = dict(options)

        self.images: List[Any] = []
        """The relaxed band as ASE ``Atoms``, endpoints included, after
        :meth:`run`. Empty before."""
        self.energies: Optional[np.ndarray] = None
        """Energy of every image in eV, endpoints included. ``None`` before
        :meth:`run`."""
        self.converged = False
        """True when the band met the force criterion."""
        self.oracle_calls = 0
        """All oracle calls of the run. They cover the endpoints, the initial design,
        the outer iterations and the final validation, which includes the index
        certificate when it runs."""
        self.certified = False
        """True when the band index certificate holds. The certificate is off
        unless ``force_stop_certificate=True`` is passed as an option."""
        self.index = 0
        """Negative-mode count of the band index certificate; 0 when no
        certificate was stored."""
        self.n_certificate_calls = 0
        """True oracle evaluations that the index certificate spent. They are
        included in :attr:`oracle_calls` and not in
        ``result.oracle_calls_to_convergence``."""
        self.barrier: Optional[float] = None
        """Forward barrier in eV, the energy of the highest image minus the
        energy of the reactant. ``None`` before :meth:`run`."""
        self.max_energy_image: Optional[int] = None
        """Index of the highest-energy image, counting the reactant as 0.
        ``None`` before :meth:`run`."""
        self.result: Any = None
        """The raw ``GPNEBResult`` of the last run."""

    @classmethod
    def from_con(
        cls, reactant: Any, product: Any, calculator: Any, **kwargs: Any
    ) -> "GPLocalBand":
        """Band between two ``.con`` files read with readcon.

        The first frame of each file is the endpoint; the fixed-atom flags
        become ``FixAtoms`` constraints and the cell is periodic along its
        nonzero vectors.
        """
        import readcon

        def endpoint(path: Any) -> Any:
            # readcon reports a zero box periodic; a zero lattice vector
            # repeats nothing, so the band stays non-periodic along it.
            atoms = readcon.read_first_frame(str(path)).to_ase()
            lengths = np.linalg.norm(atoms.cell.array, axis=1)
            atoms.pbc = np.asarray(atoms.pbc, dtype=bool) & (lengths > 0)
            return atoms

        return cls(endpoint(reactant), endpoint(product), calculator, **kwargs)

    # -- pieces ---------------------------------------------------------

    def _band_coordinates(self, atoms: Any) -> np.ndarray:
        return (
            np.asarray(atoms.get_positions(), dtype=np.float64)[self._moving]
            .reshape(-1)
            .copy()
        )

    def _atoms_at(self, band_coordinates: Sequence[float] | np.ndarray) -> Any:
        atoms = self._template.copy()
        positions = np.asarray(atoms.get_positions(), dtype=np.float64)
        positions[self._moving] = np.asarray(
            band_coordinates, dtype=np.float64
        ).reshape(-1, 3)
        atoms.set_positions(positions, apply_constraint=False)
        return atoms

    def _oracle(self, band_coordinates):
        atoms = self._atoms_at(band_coordinates)
        atoms.calc = self.calculator
        energy = float(atoms.get_potential_energy())
        forces = np.asarray(atoms.get_forces(apply_constraint=False), dtype=np.float64)
        if forces.shape != (len(atoms), 3):
            raise ValueError("oracle forces must have one 3-vector per atom")
        gradient = (-forces[self._moving]).reshape(-1).copy()
        if not np.isfinite(energy) or not np.isfinite(gradient).all():
            raise ValueError("oracle energy and forces must be finite")
        return energy, gradient

    def config(self, fmax: float, steps: int, norm: Optional[str]) -> Any:
        """The ``GPNEBConfig`` of a run; fields in ``options`` are set last."""
        from gpridge._core import ConvergenceNorm

        cfg = _periodic_defaults().config
        cfg.conv_tol = float(fmax)
        cfg.max_outer_iter = int(steps)
        cfg.n_atoms = int(self._moving.size)
        cfg.atomic_numbers = [int(z) for z in self._numbers[self._moving]]
        cfg.moving_atoms = [True] * int(self._moving.size)
        cfg.frozen_positions = (
            np.asarray(self._template.get_positions(), dtype=np.float64)[self._frozen]
            .reshape(-1)
            .copy()
        )
        cfg.frozen_atomic_numbers = [int(z) for z in self._numbers[self._frozen]]
        if self.periodic:
            if bool(np.all(self._periodic_axes)):
                cfg.cell = [float(x) for x in self._template.cell.array.reshape(-1)]
            else:
                # Open axes are zero rows, the form every distance
                # consumer reads as non-periodic.
                cell = np.array(self._template.cell.array, dtype=np.float64, copy=True)
                cell[~self._periodic_axes] = 0.0
                cfg.cell = [float(x) for x in cell.reshape(-1)]
        cfg.spring_constant = self.spring_constant
        cfg.spring_constant_min = self.spring_constant
        cfg.climbing_image = self.climb
        cfg.lbfgs_max_move = self.max_move
        cfg.use_idpp = self.initial == "idpp"
        cfg.use_sidpp = self.initial == "sidpp"
        cfg.seed = self.seed
        cfg.verbose = self.verbose
        if norm is not None:
            if norm not in _NORMS:
                raise ValueError(f"norm must be one of {', '.join(_NORMS)}")
            cfg.convergence_force_norm = getattr(ConvergenceNorm, norm.upper())
        for name, value in self.options.items():
            if not hasattr(cfg, name):
                raise AttributeError(f"GPNEBConfig has no field {name}")
            if name == "vibrational_stencil" and isinstance(value, str):
                from gpridge._core import VibrationalStencil

                stencil_map = {
                    "full": VibrationalStencil.Full,
                    "vibrational": VibrationalStencil.Vibrational,
                    "lanczos": VibrationalStencil.Lanczos,
                }
                key = value.lower()
                if key not in stencil_map:
                    raise ValueError(
                        "vibrational_stencil must be full, vibrational, or lanczos"
                    )
                value = stencil_map[key]
            setattr(cfg, name, value)
        return cfg

    # -- run ------------------------------------------------------------

    def run(
        self,
        fmax: Optional[float] = None,
        steps: Optional[int] = None,
        norm: Optional[str] = None,
    ) -> bool:
        """Relax the band until every image meets ``fmax`` (eV/A).

        ``steps`` bounds the rounds, each of which measures one image.
        ``norm`` selects the norm of the band force that ``fmax`` bounds
        (``"l2"`` over the moving atoms, ``"linf"``, or
        ``"max_force_on_atom"``); ``None`` keeps the library's choice.
        ``fmax`` and ``steps`` default to the shared periodic-band record.
        Returns whether the band converged.
        """
        defaults = _periodic_defaults()
        if fmax is None:
            fmax = defaults.fmax
        if steps is None:
            steps = defaults.steps
        from gpridge._core import gp_neb

        result = gp_neb(
            self._oracle,
            self._band_coordinates(self._template),
            self._band_coordinates(self._product),
            self.n_images,
            self.config(fmax, steps, norm),
        )
        self.result = result
        self.converged = bool(result.converged)
        self.oracle_calls = int(result.oracle_calls)
        self.certified = bool(result.certified)
        self.index = int(result.index)
        self.n_certificate_calls = int(result.n_certificate_calls)
        self.barrier = float(result.barrier_energy)
        self.max_energy_image = int(result.max_energy_image)
        self.energies = np.asarray(result.image_energies(), dtype=np.float64)
        self.images = [
            self._atoms_at(result.image_positions(i)) for i in range(self.n_images + 2)
        ]
        return self.converged

    def __repr__(self) -> str:
        return (
            f"GPLocalBand(moving={self._moving.size}, fixed={self._frozen.size}, "
            f"n_images={self.n_images}, converged={self.converged})"
        )


def _periodic_defaults():
    """The one record of the periodic-band defaults, shared with the C API."""
    from gpridge._core import periodic_band_defaults

    return periodic_band_defaults()


def search_local(
    oracle,
    initial,
    final,
    n_images: int = 8,
    *,
    fmax: float = 0.05,
    steps: int = 50,
    atoms_config=None,
    box=None,
    config=None,
    local_config=None,
    gp=None,
    init_data=None,
):
    """Run the local band, the Python binding of ``gpr_neb_search_local``."""
    from gpridge._core import GPNEBConfig, NEBMode, neb_search_local

    coordinates = np.asarray(initial, dtype=np.float64).reshape(-1)
    product = np.asarray(final, dtype=np.float64).reshape(-1)
    if coordinates.size != product.size or coordinates.size == 0:
        raise ValueError("initial and final must be non-empty and the same length")
    if (
        coordinates.size % 3 != 0
        or not np.isfinite(coordinates).all()
        or not np.isfinite(product).all()
    ):
        raise ValueError(
            "initial and final must be finite and hold three components per atom"
        )
    if n_images < 1:
        raise ValueError("n_images must be at least 1")
    if config is None:
        config = GPNEBConfig()
        config.conv_tol = float(fmax)
        config.max_outer_iter = int(steps)
        config.n_atoms = int(coordinates.size // 3)
        config.verbose = False
        config.mode = NEBMode.GP_LOCAL
    box_arr = np.asarray(box, dtype=np.float64).reshape(-1) if box is not None else None
    return neb_search_local(
        oracle,
        coordinates,
        product,
        int(n_images),
        atoms_config=atoms_config,
        box=box_arr,
        config=config,
        local_config=local_config,
        gp=gp,
        init_data=init_data,
    )


def search_periodic(
    oracle,
    initial,
    final,
    n_images: int = 8,
    *,
    atoms_config=None,
    box=None,
    periodic_config=None,
    local_config=None,
    gp=None,
    init_data=None,
):
    """Run the periodic local band, the Python binding of ``gpr_neb_search_periodic``."""
    from gpridge._core import neb_search_periodic

    coordinates = np.asarray(initial, dtype=np.float64).reshape(-1)
    product = np.asarray(final, dtype=np.float64).reshape(-1)
    if coordinates.size != product.size or coordinates.size == 0:
        raise ValueError("initial and final must be non-empty and the same length")
    if (
        coordinates.size % 3 != 0
        or not np.isfinite(coordinates).all()
        or not np.isfinite(product).all()
    ):
        raise ValueError(
            "initial and final must be finite and hold three components per atom"
        )
    if n_images < 1:
        raise ValueError("n_images must be at least 1")
    box_arr = np.asarray(box, dtype=np.float64).reshape(-1) if box is not None else None
    return neb_search_periodic(
        oracle,
        coordinates,
        product,
        int(n_images),
        atoms_config=atoms_config,
        box=box_arr,
        periodic_config=periodic_config,
        local_config=local_config,
        gp=gp,
        init_data=init_data,
    )
