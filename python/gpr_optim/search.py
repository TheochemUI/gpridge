# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""One-call GP-accelerated searches.

:func:`neb`, :func:`dimer` and :func:`minimize` take a starting point, a
calculator and nothing else, run the search and return a result object.
They are thin wrappers over :class:`~gpr_optim.session.GPNEBSession`,
:class:`~gpr_optim.dimer.GPDimer` and :func:`~gpr_optim.gp_minimize`; the
algorithms are the ones those classes run.

The same names are available on the package: ``gpr_optim.neb(...)``,
``gpr_optim.dimer(...)`` and ``gpr_optim.minimize(...)``.

Units are ASE's: positions in Angstrom, energies in eV, forces in
eV/Angstrom. ``fmax`` is the norm of the force on the quantity that is
searched (the band, the dimer midpoint or the whole geometry), as in the
``--converged-force`` flag of ``gprn`` and ``gprd``. It is not ASE's
largest per-atom force.

A setting that no argument names keeps the library default. The settings of
the published runs are the named preset ``"paper"``: pass
``preset="paper"`` to :func:`neb` or :func:`dimer`.

Example::

    import gpr_optim
    from ase.calculators.emt import EMT

    result = gpr_optim.neb("reactant.con", "product.con", EMT())
    print(result.barrier, result.oracle_calls, result.converged)
    saddle = gpr_optim.dimer(result)   # warm-started from the band
"""

from __future__ import annotations

import difflib
import inspect
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from gpr_optim import _config
from gpr_optim._inputs import (
    as_atoms,
    as_images,
    check_same_system,
    fixed_atom_indices,
    is_geometry,
    positions_of,
    read_frames_with_results,
)
from gpr_optim.errors import InvalidArgumentError

DEFAULT_N_IMAGES = 8
"""Images between the endpoints of a band: the ``gprn --nimages`` default and
the production Baker board value."""

DEFAULT_SEED = 42
"""Random seed, the default of :class:`GPNEBSession`, :class:`GPDimer`,
``GPNEBConfig.seed`` and ``gprn --seed``."""

DEFAULT_MODE_NORM = 0.01
"""Norm in Angstrom of the initial dimer orientation vector. It is the
``gprd --magnitude`` default, and the norm :class:`GPDimer` gives its random
orientation. A mode passed by the caller is rescaled to it."""

_MISSING = object()


class _Recorder:
    """Collects every oracle-evaluated geometry, energy and force set.

    ``earlier`` seeds the record with the frames of a search that this one
    continues. The list is copied, so the earlier result keeps its own.
    """

    def __init__(self, earlier: Sequence = ()) -> None:
        self.frames: list[Any] = list(earlier)

    def write(self, atoms: Any, *args: Any, **kwargs: Any) -> None:
        self.frames.append(atoms)


# ---------------------------------------------------------------------------
# result objects
# ---------------------------------------------------------------------------


@dataclass
class SearchResult:
    """What every one-call search returns.

    Attributes
    ----------
    converged : bool
        True when the search met ``fmax`` and its own certificate.
    stop_reason : str
        Why the search stopped, for example ``"converged"``,
        ``"iteration_budget"`` or ``"oracle_budget"``.
    oracle_calls : int
        Evaluations of the true potential, which is the cost the surrogate
        tries to reduce.
    fmax : float
        The force tolerance the search was run with, eV/Angstrom.
    gp : gpr_optim.gp.GaussianProcess
        The surrogate trained on every oracle evaluation of the run (and of
        earlier runs that shared it). Pass it as ``gp=`` to a later search to
        warm-start it.
    calculator : ase.calculators.calculator.Calculator
        The oracle that was called.
    evaluations : list of ase.Atoms
        Every oracle-evaluated geometry in call order. Each carries its
        energy and forces in a ``SinglePointCalculator``. A :func:`neb` that
        continues from a :class:`NEBResult` starts the list with the
        evaluations of that result, so it holds the geometries of every call
        of the chain, while ``oracle_calls`` counts the last call only.
    elapsed_s : float
        Wall-clock time of the search in seconds.
    raw : object
        The underlying driver result: a ``GPNEBSessionResult``, a
        :class:`~gpr_optim.dimer.GPDimer` or a ``MinimizationResult``.
    config : gpr_optim.ResolvedConfig
        Every setting the search ran with. Pass it as ``config=`` to the same
        function to run the search again with the same settings.
    """

    converged: bool
    stop_reason: str
    oracle_calls: int
    fmax: float
    gp: Any = field(repr=False)
    calculator: Any = field(repr=False)
    evaluations: list[Any] = field(repr=False)
    elapsed_s: float = float("nan")
    raw: Any = field(default=None, repr=False)
    config: Any = field(default=None, repr=False)

    def write(self, path: Any, **kwargs: Any) -> None:
        """Write the result geometry to ``path``; see the subclass."""
        raise NotImplementedError


def _write_geometries(
    path: Any,
    geometries: Sequence,
    energies: Any,
    roles: Any,
    forces: Any = None,
):
    """Write frames to a ``.con`` file with readcon, else with ``ase.io``.

    A format that holds them gets the energy and the forces of every frame:
    ``energies`` and ``forces`` when given, else the results of the
    calculator the frame carries. A frame without finite forces is written
    without them. A ``.con`` file holds the energy only.
    """
    import os

    path = os.fspath(path)
    if path.lower().endswith((".con", ".convel")):
        try:
            import readcon
        except ImportError as exc:
            raise ImportError(
                "writing .con files needs the readcon package; install it "
                "with `pip install readcon`, or write .xyz instead"
            ) from exc
        frames = []
        for i, atoms in enumerate(geometries):
            plain = atoms.copy()
            plain.calc = None
            frame = readcon.ConFrame.from_ase(plain)
            frame.metadata["pbc"] = plain.pbc.tolist()
            frame.metadata["lattice_vectors"] = plain.cell.tolist()
            if energies is not None and np.isfinite(energies[i]):
                frame.set_energy(float(energies[i]))
            if roles is not None:
                frame.set_string_metadata("role", roles[i])
            frames.append(frame)
        readcon.write_con(path, frames)
        return
    from ase import io
    from ase.calculators.singlepoint import SinglePointCalculator

    clean = []
    for i, atoms in enumerate(geometries):
        plain = atoms.copy()
        results = getattr(atoms.calc, "results", None) or {}
        energy = results.get("energy")
        if energies is not None and np.isfinite(energies[i]):
            energy = energies[i]
        frame_forces = forces[i] if forces is not None else results.get("forces")
        values = {}
        if energy is not None:
            values["energy"] = float(energy)
        if frame_forces is not None and np.all(np.isfinite(frame_forces)):
            values["forces"] = np.asarray(frame_forces, dtype=np.float64)
        if values:
            for key in values:
                plain.info.pop(key, None)
            plain.calc = SinglePointCalculator(plain, **values)
        clean.append(plain)
    io.write(path, clean if len(clean) > 1 else clean[0])


def _single_point(atoms: Any, energy: float, forces: np.ndarray | None):
    from ase.calculators.singlepoint import SinglePointCalculator

    out = atoms.copy()
    values = {"energy": float(energy)}
    if forces is not None:
        values["forces"] = np.asarray(forces, dtype=np.float64)
    out.calc = SinglePointCalculator(out, **values)
    return out


@dataclass
class NEBResult(SearchResult):
    """Result of :func:`neb`.

    Attributes
    ----------
    images : list of ase.Atoms
        The relaxed band, reactant and product included. Energies are in
        ``atoms.info["energy"]``.
    energies : numpy.ndarray
        Energy of every image in eV, shape ``(n_images,)``. Where
        ``measured`` is True the value is the oracle's; elsewhere it is the
        surrogate's estimate.
    forces : numpy.ndarray
        Forces of every image in eV/Angstrom, shape ``(n_images, n_atoms, 3)``.
        Rows where ``measured`` is False are ``nan``: the search never
        evaluated the oracle at that final geometry, and a surrogate force
        is not reported as a result.
    measured : numpy.ndarray
        Boolean mask, shape ``(n_images,)``: True for the images whose final
        geometry the oracle evaluated. It includes the endpoints, and the
        saddle image when the search converged.
    saddle_index : int
        Index of the highest-energy image, counting the reactant as 0.
    saddle : ase.Atoms
        The highest-energy image with its energy (and forces, when
        measured) in a ``SinglePointCalculator``.
    barrier, reverse_barrier : float
        Highest image energy minus the reactant and the product energy, eV.
    certified : bool
        True when the band index certificate holds.
    convergence_status : str
        ``"force_tolerance"``, ``"model_noise_floor"`` or ``"not_converged"``.
    outer_iterations : int
        Outer iterations the search ran.
    oracle_calls_to_convergence : int
        Oracle calls of the search itself, without the post-convergence
        validation and certificate.
    model_profile, acquisition : optional
        The surrogate profile and the acquisition rule the search ran with
        when the call, its preset or its configuration named them, else
        ``None``. :func:`neb` given this result reuses both unless the call
        names others, as it reuses ``gp``.
    """

    images: list[Any] = field(default_factory=list, repr=False)
    energies: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    forces: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    measured: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    saddle_index: int = -1
    barrier: float = float("nan")
    reverse_barrier: float = float("nan")
    certified: bool = False
    convergence_status: str = "not_converged"
    outer_iterations: int = 0
    oracle_calls_to_convergence: int = 0
    model_profile: Any = None
    acquisition: str | None = None

    @property
    def saddle(self):
        """The highest-energy image with its energy attached."""
        i = self.saddle_index
        forces = self.forces[i] if self.measured[i] else None
        return _single_point(self.images[i], self.energies[i], forces)

    @property
    def positions(self) -> np.ndarray:
        """Positions of the band, shape ``(n_images, n_atoms, 3)``."""
        return positions_of(self.images)

    @property
    def tangent(self) -> np.ndarray:
        """Unit tangent of the band at the saddle image, shape
        ``(n_atoms, 3)``: the central difference of its two neighbours."""
        i = min(max(self.saddle_index, 1), len(self.images) - 2)
        pos = self.positions
        t = np.array(pos[i + 1] - pos[i - 1], dtype=np.float64)
        template = self.images[0]
        if np.any(template.pbc) and np.any(template.cell.array):
            from ase.geometry import find_mic

            delta, _ = find_mic(t, template.cell, template.pbc)
            t = np.asarray(delta, dtype=np.float64)
        fixed = fixed_atom_indices(template)
        if fixed:
            t[fixed] = 0.0
        return t / np.linalg.norm(t)

    def write(self, path: Any, **kwargs: Any) -> None:
        """Write the band to ``path``: a ``.con`` file (readcon) with the
        energy and role of each frame, or any format ``ase.io.write``
        knows (``.xyz``, ``.traj``)."""
        n = len(self.images)
        roles = ["intermediate"] * n
        roles[0], roles[-1] = "reactant", "product"
        roles[self.saddle_index] = "saddle"
        _write_geometries(path, self.images, self.energies, roles, self.forces)

    def __repr__(self) -> str:
        return (
            f"NEBResult(converged={self.converged}, barrier={self.barrier:.4f} eV, "
            f"oracle_calls={self.oracle_calls}, images={len(self.images)}, "
            f"stop_reason={self.stop_reason!r})"
        )


@dataclass
class DimerResult(SearchResult):
    """Result of :func:`dimer`.

    Attributes
    ----------
    atoms : ase.Atoms
        The final dimer midpoint (the saddle when ``converged``), with its
        energy and forces in a ``SinglePointCalculator``. ``saddle`` is the
        same object.
    energy : float
        Energy of the final midpoint in eV, on the calculator's absolute
        scale.
    forces : numpy.ndarray
        Forces at the final midpoint in eV/Angstrom, shape ``(n_atoms, 3)``,
        zero on fixed atoms.
    curvature : float
        Curvature of the energy along the final dimer orientation in
        eV/Angstrom^2. It is negative at a first-order saddle. It is nan
        when the search stopped on the starting forces, before the first
        rotation.
    certified : bool
        True when the index stencil at the force stop found one negative
        mode.
    mode : numpy.ndarray
        The dimer orientation when the search stopped, shape
        ``(n_atoms, 3)``, norm ``DEFAULT_MODE_NORM``, zero on fixed atoms.
        It is the lowest-curvature direction that the dimer found, and it
        equals ``initial_mode`` when the search stopped before the first
        rotation. Pass it as ``mode=`` to a later search.
    initial_mode : numpy.ndarray
        The orientation the search started with, same shape and norm.
    outer_iterations : int
        Outer relaxation phases the search ran.
    """

    atoms: Any = None
    energy: float = float("nan")
    forces: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    curvature: float = float("nan")
    certified: bool = False
    mode: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    initial_mode: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    outer_iterations: int = 0

    @property
    def saddle(self):
        """The final midpoint; same object as :attr:`atoms`."""
        return self.atoms

    def write(self, path: Any, **kwargs: Any) -> None:
        """Write the final midpoint to ``path`` (``.con`` or any ASE format)."""
        _write_geometries(
            path, [self.atoms], [self.energy], ["saddle"], [self.forces]
        )

    def __repr__(self) -> str:
        return (
            f"DimerResult(converged={self.converged}, energy={self.energy:.4f} eV, "
            f"oracle_calls={self.oracle_calls}, curvature={self.curvature:.4f}, "
            f"stop_reason={self.stop_reason!r})"
        )


@dataclass
class MinimizeResult(SearchResult):
    """Result of :func:`minimize`.

    ``stop_reason`` is ``"converged"``, ``"oracle_budget"`` when the search
    spent ``max_oracle_calls``, ``"iteration_budget"`` when it ran ``steps``
    iterations, or ``"not_converged"`` when it stopped before either limit
    because the surrogate or the oracle gave a value that is not finite or
    the step could not be taken.

    Attributes
    ----------
    atoms : ase.Atoms
        The final geometry with its energy and forces in a
        ``SinglePointCalculator``. It is the converged point, or the
        lowest-energy evaluation when the search did not converge.
    energy : float
        Energy of ``atoms`` in eV.
    forces : numpy.ndarray
        Forces at ``atoms`` in eV/Angstrom, shape ``(n_atoms, 3)``.
    iterations : int
        Iterations the search ran.
    energy_trajectory : list of float
        Energy after each iteration in eV.
    """

    atoms: Any = None
    energy: float = float("nan")
    forces: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    iterations: int = 0
    energy_trajectory: list[float] = field(default_factory=list, repr=False)

    def write(self, path: Any, **kwargs: Any) -> None:
        """Write the final geometry to ``path`` (``.con`` or any ASE format)."""
        _write_geometries(
            path, [self.atoms], [self.energy], ["minimum"], [self.forces]
        )

    def __repr__(self) -> str:
        return (
            f"MinimizeResult(converged={self.converged}, energy={self.energy:.4f} eV, "
            f"oracle_calls={self.oracle_calls}, stop_reason={self.stop_reason!r})"
        )


# ---------------------------------------------------------------------------
# argument handling
# ---------------------------------------------------------------------------


def _check_fmax(fmax: Any, name: str = "fmax") -> float:
    try:
        value = float(fmax)
    except (TypeError, ValueError):
        raise InvalidArgumentError(
            f"{name} must be a positive number in eV/Angstrom; got {fmax!r}"
        ) from None
    if not np.isfinite(value) or value <= 0.0:
        raise InvalidArgumentError(
            f"{name} must be a positive number in eV/Angstrom; got {fmax!r}"
        )
    return value


def _preset_arguments(preset: Any, band: bool) -> dict:
    """The arguments that a named preset sets, under the names of the one-call
    functions; none for ``None``. A dimer takes the tolerance only."""
    if preset is None:
        return {}
    if not isinstance(preset, str):
        raise InvalidArgumentError(
            f"preset must be the name of a preset, such as 'paper'; got {preset!r}"
        )
    from gpr_optim._core import search_preset

    values = search_preset(preset)
    chosen = {"fmax": values["force_tolerance"]}
    if band:
        chosen["model_profile"] = values["band_model_profile"]
    return chosen


def _check_steps(steps: Any) -> int | None:
    if steps is None:
        return None
    if isinstance(steps, bool) or int(steps) != steps or int(steps) < 1:
        raise InvalidArgumentError(
            f"steps must be a positive integer (outer iterations); got {steps!r}"
        )
    return int(steps)


def _pick(name: str, value: Any, chosen: Mapping, loaded: Any, default: Any) -> Any:
    """The setting ``name`` of a search: the argument if the caller passed
    one, else the value of the preset, else that of the configuration, else
    ``default``."""
    if value is not None and name in _config.given():
        return value
    if name in chosen:
        return chosen[name]
    if loaded is not None and name in loaded.values:
        return loaded.values[name]
    return default


def _resolve_calculator(calculator: Any, candidates: Sequence[Any], what: str) -> Any:
    """The oracle: the argument, else the calculator of a starting geometry."""
    if calculator is None:
        for geometry in candidates:
            calc = getattr(geometry, "calc", None)
            if calc is not None:
                calculator = calc
                break
    if calculator is None:
        raise InvalidArgumentError(
            f"{what} needs a calculator to evaluate energies and forces; pass "
            "calculator=<ase calculator> (for example ase.calculators.emt.EMT()) "
            "or attach one with atoms.calc = ..."
        )
    if not (
        hasattr(calculator, "get_potential_energy")
        or (hasattr(calculator, "calculate") and hasattr(calculator, "get_property"))
    ):
        raise InvalidArgumentError(
            "calculator must be an ASE calculator with get_potential_energy "
            f"and get_forces; got {type(calculator).__name__}. Wrap other "
            "potentials in an ase.calculators.calculator.Calculator"
        )
    return calculator


def _is_calculator(obj: Any) -> bool:
    """True for an ASE-calculator-like object that is not a geometry."""
    if is_geometry(obj) or isinstance(obj, (str, bytes, os.PathLike, list, tuple)):
        return False
    if isinstance(obj, np.ndarray):
        return False
    return hasattr(obj, "get_potential_energy")


def _geometry_calc(obj: Any) -> Any:
    """The calculator attached to a geometry, or to the first of a list."""
    if is_geometry(obj):
        return getattr(obj, "calc", None)
    if isinstance(obj, (list, tuple)):
        for item in obj:
            calc = _geometry_calc(item)
            if calc is not None:
                return calc
    return None


def _resolve_gp(gp: Any):
    from gpr_optim.gp import GaussianProcess

    if gp is None:
        return GaussianProcess()
    if not hasattr(gp, "add_evaluated_observation"):
        raise InvalidArgumentError(
            "gp must be a gpr_optim.GaussianProcess (for example the gp of an "
            f"earlier result) or None; got {type(gp).__name__}"
        )
    return gp


def _keywords(func: Any) -> set:
    """Names that ``func`` takes as keyword-only arguments."""
    return {
        name
        for name, p in inspect.signature(func).parameters.items()
        if p.kind is p.KEYWORD_ONLY
    }


def _own_names(func: Any) -> set:
    """Every named parameter of ``func`` except ``**kwargs``."""
    return {
        name
        for name, p in inspect.signature(func).parameters.items()
        if p.kind is not p.VAR_KEYWORD
    }


def _route_options(
    options: dict, targets: dict, owner: str, own: Sequence[str] = ()
) -> dict:
    """Split ``options`` by the callable that accepts each name.

    ``targets`` maps a label to a callable. The result maps each label to the
    keyword arguments for it. An unknown name raises with the nearest known
    names. ``own`` lists the parameters of the calling function, which count
    for suggestions only.
    """
    accepted = {label: _keywords(func) for label, func in targets.items()}
    routed: dict = {label: {} for label in targets}
    for name, value in options.items():
        for label, names in accepted.items():
            if name in names:
                routed[label][name] = value
                break
        else:
            known = sorted(set().union(*accepted.values(), own))
            near = difflib.get_close_matches(name, known, n=3)
            hint = f"; did you mean {', '.join(near)}?" if near else "."
            raise InvalidArgumentError(
                f"{owner} got an unknown argument {name!r}{hint} "
                f"See the {owner} docstring for the accepted names"
            )
    return routed


def _check_fixed_atoms_hold(images: Sequence) -> None:
    """Raise unless ``FixAtoms`` leaves moving atoms and holds fixed ones still."""
    fixed = fixed_atom_indices(images[0])
    if not fixed:
        return
    if len(fixed) >= len(images[0]):
        raise InvalidArgumentError(
            "every atom of reactant is fixed, so neb() has nothing to move; "
            "remove some FixAtoms constraints"
        )
    reference = np.asarray(images[0].get_positions())[fixed]
    for i, image in enumerate(images[1:], start=1):
        moved = np.flatnonzero(
            np.any(np.asarray(image.get_positions())[fixed] != reference, axis=1)
        )
        if moved.size:
            raise InvalidArgumentError(
                f"fixed atom {fixed[int(moved[0])]} sits at different positions "
                f"in image 0 and image {i}; the band cannot move FixAtoms "
                "atoms. Give every image the same coordinates for the fixed "
                "atoms, or remove the constraint"
            )


def _no_oracle_budget(owner: str, name: str) -> InvalidArgumentError:
    return InvalidArgumentError(
        f"{owner} has no {name}; the GP-NEB search is bounded by steps= (outer "
        "iterations). Use steps=, or run dimer() or minimize(), which take "
        f"{name}"
    )


# ---------------------------------------------------------------------------
# NEB
# ---------------------------------------------------------------------------


def _build_band(
    reactant: Any,
    product: Any,
    n_images: int | None,
    path_method: str,
    spring_constant: float,
    sidpp_alpha: float,
    species: Sequence | None,
    cell: Any,
    pbc: Any,
    default_n_images: int = DEFAULT_N_IMAGES,
):
    """The initial band as a list of Atoms, endpoints included.

    ``default_n_images`` is the image count for a pair of endpoints when
    ``n_images`` is None. It has no effect on a band that is passed whole.
    """
    from gpr_optim.ase_bridge import images_from_endpoints

    band = as_images(reactant, argument="reactant", species=species, cell=cell, pbc=pbc)
    if band is not None and len(band) == 2 and product is None:
        reactant, product, band = band[0], band[1], None
    if band is not None:
        if product is not None:
            raise InvalidArgumentError(
                "reactant is already a band of images, so product must be "
                "None; pass the band alone, or pass a single reactant "
                "geometry with product"
            )
        if len(band) < 3:
            raise InvalidArgumentError(
                f"a band needs at least 3 images (reactant, one image, "
                f"product); reactant holds {len(band)}"
            )
        if n_images is not None and n_images != len(band) - 2:
            raise InvalidArgumentError(
                f"n_images={n_images} does not match the band of {len(band)} "
                f"images, which has {len(band) - 2} between the endpoints; "
                "drop n_images when you pass a band"
            )
        check_same_system(band, "reactant")
        return band
    if product is None:
        raise InvalidArgumentError(
            "neb() needs a product geometry: pass neb(reactant, product, "
            "calculator), or pass a band as the first argument (a list of "
            "Atoms, a multi-frame file, or an earlier NEBResult)"
        )
    r = as_atoms(reactant, argument="reactant", species=species, cell=cell, pbc=pbc)
    p = as_atoms(product, argument="product", species=species, cell=cell, pbc=pbc)
    check_same_system([r, p], "endpoint")
    _check_fixed_atoms_hold([r, p])
    if np.array_equal(r.get_positions(), p.get_positions()):
        raise InvalidArgumentError(
            "reactant and product have identical positions, so there is no "
            "path between them; pass two different minima"
        )
    n_inter = default_n_images if n_images is None else n_images
    if isinstance(n_inter, bool) or int(n_inter) != n_inter or int(n_inter) < 1:
        raise InvalidArgumentError(
            f"n_images is the number of images between the endpoints and "
            f"must be a positive integer; got {n_images!r}"
        )
    return images_from_endpoints(
        r,
        p,
        int(n_inter),
        path_method=path_method,
        spring_constant=spring_constant,
        sidpp_alpha=sidpp_alpha,
    )


@_config.tracks_given
def neb(
    reactant: Any,
    product: Any = None,
    calculator: Any = None,
    *,
    n_images: int | None = None,
    climbing: bool = True,
    fmax: float | None = None,
    steps: int | None = None,
    path_method: str | None = None,
    gp: Any = None,
    species: Sequence | None = None,
    cell: Any = None,
    pbc: Any = None,
    model_profile: Any = None,
    acquisition: str | None = None,
    preset: str | None = None,
    seed: int = DEFAULT_SEED,
    verbose: bool = False,
    logfile: Any = None,
    trajectory: Any = None,
    config: Any = None,
    **options: Any,
) -> NEBResult:
    """GP-accelerated nudged elastic band, climbing-image by default.

    The band between ``reactant`` and ``product`` is relaxed on a
    Gaussian-process surrogate that is trained on the oracle calls the search
    makes. This wraps :class:`~gpr_optim.session.GPNEBSession`. Every
    setting that no argument names keeps the default of ``GPNEBConfig`` and
    ``OCINEBConfig``, not a default of :class:`GPNEBSession`. ``gprn`` has
    the same defaults but one: without ``--hyperparameter-mode``, a ``gprn``
    built with rgmin, the default, fits the hyperparameters of the
    ``extended`` profile with rgmin L-BFGS, where
    ``GPNEBConfig.hyperparameter_mode`` is SCG.

    Parameters
    ----------
    reactant : ase.Atoms, str, os.PathLike, sequence, numpy.ndarray or NEBResult
        The first endpoint, or the whole starting band. A band is a list of
        ``Atoms`` or file paths, a file with several frames, an array of
        shape ``(n_images, n_atoms, 3)``, or an earlier :class:`NEBResult`
        (the search continues from its band, with its calculator, its GP and
        the chain settings of that GP, its model profile and acquisition,
        and its record of evaluations).
        A file is read with readcon when it ends in ``.con`` and with ASE
        otherwise. An array needs ``species``.
    product : ase.Atoms, str, os.PathLike or numpy.ndarray, optional
        The second endpoint. Leave it out when ``reactant`` is a band.
    calculator : ase.calculators.calculator.Calculator, optional
        The oracle. The default is the calculator attached to ``reactant``.
        When you pass a band, a calculator may take the place of
        ``product``: ``neb(band, calc)`` works.
    n_images : int, optional
        Images between the endpoints. Default ``DEFAULT_N_IMAGES`` (8, as
        ``gprn --nimages``). With a band, including an earlier
        :class:`NEBResult`, it is the band's length minus 2 and need not be
        given; a different value raises :class:`InvalidArgumentError`.
    climbing : bool, default True
        Let the highest image climb to the saddle point.
    fmax : float, optional
        Force tolerance of the band in eV/Angstrom. The default is the
        tolerance of ``preset``, or without one ``GPNEBConfig.conv_tol``,
        0.05.
    steps : int, optional
        Outer-iteration budget. The default is ``GPNEBConfig.max_outer_iter``,
        200.
    path_method : str, optional
        Seed path between two endpoints: ``"linear"``, ``"idpp"``,
        ``"idpp_collective"``, ``"sidpp"`` or ``"sidpp_geodesic"``. The
        default follows the band flags of ``GPNEBConfig`` as ``gprn`` does:
        ``use_idpp`` is False, so the band is a linear interpolation. It is
        not used when you pass a band.
    gp : gpr_optim.GaussianProcess, optional
        Surrogate that receives the observations. Default a new
        ``GaussianProcess()``. Pass the ``gp`` of an earlier result to keep
        one growing training set. The band search itself starts with a fresh
        surrogate, so it measures the images again; a later :func:`dimer`
        call uses the whole set.
    species, cell, pbc
        For array inputs: one chemical symbol or atomic number per atom, the
        cell in Angstrom, and periodicity (default open).
    model_profile : str or GPModelProfile or None, default None
        GP model profile: ``"extended"``, ``"chemgp"`` or ``"gprd_zbl"``.
        ``None`` keeps the band profile of ``preset``, or without one
        ``GPNEBConfig.model_profile``, ``extended``. Continuing from a
        :class:`NEBResult`, ``None`` keeps the profile of that result.
    acquisition : str, optional
        Rule that picks the next image to measure, a name that
        :func:`~gpr_optim.session.map_acquisition` knows. The default keeps
        ``GPNEBConfig.acquisition``, TPE, or the rule of the
        :class:`NEBResult` that the search continues.
    preset : str, optional
        Name of a preset of :func:`~gpr_optim.search_preset`. ``"paper"``
        holds the settings of the published runs: a tolerance of 0.0514221
        eV/Angstrom (1e-3 Hartree/Bohr) and the ``gprd_zbl`` profile. The
        preset replaces the values of ``config``, and a ``fmax`` or
        ``model_profile`` that you pass replaces the value of the preset.
    seed : int, default 42
        Random seed.
    verbose : bool, default False
        Write the C++ progress report to standard error.
    logfile, trajectory
        One line per oracle call, and a ``.con`` trajectory of every
        evaluated geometry with energy and forces. See
        :class:`GPNEBSession`.
    config : str, os.PathLike, mapping, GPNEBConfig or ResolvedConfig, optional
        The full configuration of the search: the path of a TOML or Cap'n
        Proto file that ``gprn --config`` reads, a mapping with the same
        tables (``{"band": {"nimages": 12}}``), a ``GPNEBConfig``, or the
        ``config`` of an earlier result. Its values replace the library
        defaults above; a keyword argument that you pass and the values of
        ``preset`` replace the values of the configuration. A key that the
        configuration leaves out takes the schema default, which is the
        library default, as in ``gprn``. A file or a mapping needs a build
        with Cap'n Proto support. The result records the settings it ran
        with in ``result.config``. See :mod:`gpr_optim._config`.
    **options
        Any other keyword of :class:`GPNEBSession` (for example
        ``geometric_spring=True``) or of its ``run`` method (for example
        ``lbfgs_max_move``). An unknown name raises
        :class:`~gpr_optim.errors.InvalidArgumentError`.

    Returns
    -------
    NEBResult

    Raises
    ------
    InvalidArgumentError
        For an argument the search cannot use, among them an unknown
        ``preset``, ``model_profile``, ``acquisition`` or ``path_method``.
    UnsupportedError
        For a ``config`` file or mapping in a build without Cap'n Proto
        support.
    """
    from gpr_optim.baker_board import resolve_model_profile
    from gpr_optim.session import GPNEBSession, map_acquisition

    if "max_oracle_calls" in options or "max_wall_seconds" in options:
        raise _no_oracle_budget(
            "neb()",
            "max_oracle_calls" if "max_oracle_calls" in options else "max_wall_seconds",
        )
    if "n_intermediate" in options:
        raise InvalidArgumentError(
            "neb() calls the images between the endpoints n_images; use "
            "n_images=, which matches gprn --nimages"
        )
    for old, new in (("climb", "climbing"), ("oracle", "calculator")):
        if old in options:
            raise InvalidArgumentError(
                f"neb() takes {new}=, not {old}=; the name is the same in dimer()"
            )
    if "use_idpp" in options:
        raise InvalidArgumentError(
            "neb() chooses the seed path with path_method='idpp' or "
            "path_method='linear', not use_idpp"
        )
    chosen = _preset_arguments(preset, band=True)
    loaded = _config.load(config, "neb")
    base_neb, base_oci = _config.library_band_settings()
    if loaded is not None:
        base_neb.update(loaded.gpneb)
        base_oci.update(loaded.ocineb)
    fmax = _check_fmax(_pick("fmax", fmax, chosen, loaded, base_neb["conv_tol"]))
    steps = _check_steps(
        _pick("steps", steps, chosen, loaded, base_neb["max_outer_iter"])
    )
    climbing = bool(
        _pick("climbing", climbing, chosen, loaded, base_neb["climbing_image"])
    )
    seed = int(_pick("seed", seed, chosen, loaded, base_neb["seed"]))
    model_profile = _pick("model_profile", model_profile, chosen, loaded, None)
    path_method = _pick("path_method", path_method, chosen, loaded, None)
    default_n_images = int(_pick("n_images", None, chosen, loaded, DEFAULT_N_IMAGES))
    if model_profile is not None:
        resolve_model_profile(model_profile)
    if acquisition is not None:
        map_acquisition(acquisition)

    if product is not None and calculator is None and _is_calculator(product):
        calculator, product = product, None
    continuing = isinstance(reactant, NEBResult)
    candidates = [_geometry_calc(reactant), _geometry_calc(product)]
    if continuing:
        if product is not None:
            raise InvalidArgumentError(
                "reactant is an earlier NEBResult, so product must be None; the "
                "search continues from the band of that result"
            )
        previous = reactant
        calculator = calculator if calculator is not None else previous.calculator
        gp = gp if gp is not None else previous.gp
        if model_profile is None:
            model_profile = previous.model_profile
        if acquisition is None:
            acquisition = previous.acquisition
        reactant = [image.copy() for image in previous.images]
    if calculator is None:
        calculator = next((c for c in candidates if c is not None), None)
    gp_given = gp is not None

    spring = float(options.get("spring_constant", base_neb["spring_constant"]))
    alpha = float(options.get("sidpp_alpha", base_neb["sidpp_alpha"]))
    if path_method is None:
        path_method = _config.seed_path_method(base_neb)
    images = _build_band(
        reactant,
        product,
        n_images,
        path_method,
        spring,
        alpha,
        species,
        cell,
        pbc,
        default_n_images=default_n_images,
    )
    _check_fixed_atoms_hold(images)
    calculator = _resolve_calculator(calculator, [], "neb()")
    gp = _resolve_gp(gp)

    routed = _route_options(
        options,
        {"session": GPNEBSession.__init__, "run": GPNEBSession.prepare},
        "neb()",
        own=_own_names(neb),
    )
    session_kwargs = dict(routed["session"])
    if acquisition is not None:
        session_kwargs["acquisition"] = acquisition
    session = GPNEBSession(
        images,
        oracle=calculator,
        gp=gp,
        climb=bool(climbing),
        seed=seed,
        verbose=verbose,
        model_profile=model_profile,
        logfile=logfile,
        trajectory=trajectory,
        **session_kwargs,
    )
    recorder = _Recorder(previous.evaluations if continuing else ())
    session.attach(recorder)
    named = {"fmax", "steps", "climbing", "seed", *options}
    if model_profile is not None:
        named.add("model_profile")
    if acquisition is not None:
        named.add("acquisition")
    covered = _config.covered_attributes(
        named, _config.GP_CHAIN_ATTRIBUTES if gp_given else frozenset()
    )
    try:
        prepared = session.prepare(fmax, steps, **routed["run"])
        _config.apply_attributes(
            prepared.gpneb_config, base_neb, skip=covered | _config.NEB_OWNED
        )
        _config.apply_attributes(prepared.ocineb_config, base_oci, skip=covered)
        if loaded is not None:
            prepared.gp_params.update(loaded.gp_init)
            if prepared.gp_params.get("gp_nonperiodic", False):
                prepared.gpneb_config.cell = [0.0] * 9
                prepared.atoms_config.cell = [0.0] * 9
        session.compute(fmax, prepared=prepared, apply=True)
    finally:
        session.close()
    result = _neb_result(
        session, calculator, gp, recorder, fmax, model_profile, acquisition
    )
    cfg = prepared.gpneb_config
    result.config = _config.record(
        "neb",
        {
            "fmax": float(cfg.conv_tol),
            "steps": int(cfg.max_outer_iter),
            "climbing": bool(cfg.climbing_image),
            "seed": int(cfg.seed),
            "spring_constant": float(cfg.spring_constant),
            "n_images": len(images) - 2,
            "path_method": path_method,
        },
        {
            "gpneb": _config.attributes(cfg),
            "ocineb": _config.attributes(prepared.ocineb_config),
            "gp_init": {
                k: v
                for k, v in prepared.gp_params.items()
                if isinstance(v, (bool, int, float, str))
            },
        },
        loaded,
    )
    return result


def _neb_result(
    session, calculator, gp, recorder, fmax, model_profile, acquisition
) -> NEBResult:
    summary = session.result
    neb_result = summary.neb_result
    energies = np.asarray(neb_result.image_energies(), dtype=np.float64)
    images = session.images
    n_atoms = len(images[0])
    evaluated = {
        np.ascontiguousarray(f.get_positions()).tobytes(): f for f in recorder.frames
    }
    forces = np.full((len(images), n_atoms, 3), np.nan)
    measured = np.zeros(len(images), dtype=bool)
    for i, image in enumerate(images):
        frame = evaluated.get(np.ascontiguousarray(image.get_positions()).tobytes())
        if frame is not None:
            forces[i] = frame.get_forces()
            measured[i] = True
    status = getattr(neb_result, "convergence_status", "not_converged")
    return NEBResult(
        converged=bool(summary.converged),
        stop_reason=summary.stop_reason,
        oracle_calls=int(summary.oracle_calls),
        fmax=fmax,
        gp=gp,
        calculator=calculator,
        evaluations=recorder.frames,
        elapsed_s=float(summary.elapsed_s),
        raw=summary,
        images=list(images),
        energies=energies,
        forces=forces,
        measured=measured,
        saddle_index=int(summary.max_energy_image),
        barrier=float(summary.barrier_eV),
        reverse_barrier=float(summary.reverse_barrier_eV),
        certified=bool(summary.certified),
        convergence_status=str(status),
        outer_iterations=int(summary.outer_iterations),
        oracle_calls_to_convergence=int(summary.oracle_calls_to_convergence),
        model_profile=model_profile,
        acquisition=acquisition,
    )


# ---------------------------------------------------------------------------
# dimer
# ---------------------------------------------------------------------------


def _initial_mode(
    mode: Any,
    towards: Any,
    atoms: Any,
    moving: np.ndarray,
    species: Sequence | None,
) -> np.ndarray | None:
    """The initial dimer orientation, shape ``(n_atoms, 3)``, or ``None``.

    ``None`` leaves the random default of :class:`GPDimer`.
    """
    n_atoms = len(atoms)
    if mode is not None and towards is not None:
        raise InvalidArgumentError(
            "pass either mode= (a direction) or towards= (a geometry to point "
            "at), not both"
        )
    if mode is None and towards is None:
        return None
    if towards is not None:
        other = as_atoms(towards, argument="towards", species=species)
        if len(other) != n_atoms:
            raise InvalidArgumentError(
                f"towards has {len(other)} atoms but the start has {n_atoms}"
            )
        delta = other.get_positions() - atoms.get_positions()
        if np.any(atoms.pbc) and np.any(atoms.cell.array):
            from ase.geometry import find_mic

            delta, _ = find_mic(delta, atoms.cell, atoms.pbc)
        vector = np.asarray(delta, dtype=np.float64)
        argument = "towards"
    else:
        try:
            vector = np.asarray(mode, dtype=np.float64)
        except (TypeError, ValueError):
            raise InvalidArgumentError(
                "mode must be an array of shape (n_atoms, 3) in Angstrom, or "
                f"None for a random start; got {type(mode).__name__}"
            ) from None
        if vector.size != 3 * n_atoms:
            raise InvalidArgumentError(
                f"mode has {vector.size} values but the start has {n_atoms} "
                f"atoms; pass shape ({n_atoms}, 3)"
            )
        vector = vector.reshape(n_atoms, 3)
        argument = "mode"
    out = np.zeros((n_atoms, 3))
    out[moving] = vector[moving]
    norm = np.linalg.norm(out)
    if not np.isfinite(norm) or norm == 0.0:
        raise InvalidArgumentError(
            f"{argument} has zero length on the moving atoms, so it defines no "
            "direction; pass a nonzero mode or None for a random start"
        )
    return out / norm * DEFAULT_MODE_NORM


def _seed_gp(gp: Any, observations: Any) -> int:
    """Add earlier oracle evaluations to ``gp``; the number added."""
    if observations is None:
        return 0
    frames: Sequence
    if isinstance(observations, SearchResult):
        frames = observations.evaluations
    elif is_geometry(observations):
        frames = [observations]
    elif isinstance(observations, (list, tuple)):
        frames = observations
    else:
        frames = _read_frames_with_results(observations)
    count = 0
    for i, frame in enumerate(frames):
        calc = getattr(frame, "calc", None)
        try:
            energy = float(calc.get_potential_energy(frame))
            forces = np.asarray(calc.get_forces(frame), dtype=np.float64)
        except (AttributeError, NotImplementedError):
            raise InvalidArgumentError(
                f"observations[{i}] has no energy and forces; pass frames that "
                "an earlier run wrote (for example its trajectory= file, or "
                "the evaluations of a result)"
            ) from None
        gp.observe(frame, energy=energy, forces=forces)
        count += 1
    return count


def _read_frames_with_results(path: Any) -> list:
    """Frames of a file with their stored energies and forces kept."""
    return read_frames_with_results(path, "observations")


@_config.tracks_given
def dimer(
    start: Any,
    calculator: Any = None,
    mode: Any = None,
    *,
    towards: Any = None,
    fmax: float | None = None,
    steps: int | None = None,
    max_oracle_calls: int | None = None,
    max_wall_seconds: float | None = None,
    gp: Any = None,
    observations: Any = None,
    species: Sequence | None = None,
    cell: Any = None,
    pbc: Any = None,
    model_profile: Any = None,
    preset: str | None = None,
    seed: int = DEFAULT_SEED,
    verbose: bool = False,
    logfile: Any = None,
    trajectory: Any = None,
    config: Any = None,
    **options: Any,
) -> DimerResult:
    """GP-accelerated dimer search for a first-order saddle point.

    The search starts at ``start``, rotates the dimer to the lowest-curvature
    mode and climbs on a Gaussian-process surrogate that is trained on the
    oracle calls the search makes. This wraps :class:`~gpr_optim.dimer.GPDimer`.

    Parameters
    ----------
    start : ase.Atoms, str, os.PathLike, numpy.ndarray, NEBResult or DimerResult
        The starting geometry: ``Atoms``, a structure file (``.con`` through
        readcon, otherwise ASE), or an array of positions in Angstrom with
        ``species``. A :class:`NEBResult` starts from its saddle image, along
        the band tangent, with its GP and calculator. A :class:`DimerResult`
        continues from its geometry with its GP and calculator. Only
        ``FixAtoms`` constraints are honoured.
    calculator : ase.calculators.calculator.Calculator, optional
        The oracle. The default is the calculator attached to ``start``.
    mode : array_like, optional
        Initial dimer direction, shape ``(n_atoms, 3)``. Its length does not
        matter: it is rescaled to ``DEFAULT_MODE_NORM``. The default is a
        random direction over the moving atoms, drawn from ``seed``.
    towards : ase.Atoms, str, os.PathLike or numpy.ndarray, optional
        Start along the straight line to this geometry (for example the
        product): the mode is the displacement ``towards - start``, with the
        minimum image for a periodic start. Use it instead of ``mode``.
    fmax : float, optional
        Force tolerance in eV/Angstrom on the dimer midpoint. The default is
        the tolerance of ``preset``, or without one ``T_dimer`` of the dimer
        parameters, 0.1, which ``gprd`` uses too.
    steps : int, optional
        Outer-iteration budget. The default is ``num_bigiter`` of the dimer
        parameters, 300, as in ``gprd``.
    max_oracle_calls : int, optional
        Limit on evaluations of the true potential.
    max_wall_seconds : float, optional
        Wall-clock limit in seconds.
    gp : gpr_optim.GaussianProcess, optional
        Surrogate to train. Default a new one. A fitted GP, for example from
        :func:`neb`, warm-starts the search.
    observations : list of ase.Atoms, str, os.PathLike or SearchResult, optional
        Earlier oracle evaluations to add to the GP before the search. Frames
        need energy and forces; a ``trajectory=`` file of an earlier run
        qualifies.
    species, cell, pbc
        For array inputs: one chemical symbol or atomic number per atom, the
        cell in Angstrom, and periodicity (default open).
    model_profile : str or GPModelProfile or None, default None
        GP model profile: ``"extended"``, ``"chemgp"`` or ``"gprd_zbl"``.
        ``None`` keeps ``gp.model_profile`` of ``config``, or without it the
        library profile, ``extended``, as ``gprd`` does.
    preset : str, optional
        Name of a preset of :func:`~gpr_optim.search_preset`. The dimer takes
        its force tolerance, 0.0514221 eV/Angstrom for ``"paper"``, and keeps
        ``model_profile``: the profile of a preset is that of a band. The
        tolerance of the preset replaces that of ``config``, and a ``fmax``
        that you pass replaces both.
    seed : int, default 42
        Random seed of the default mode.
    verbose : bool, default False
        Write the C++ progress report to standard error.
    logfile, trajectory
        One line per oracle call, and a ``.con`` trajectory of every
        evaluated geometry with energy and forces.
    config : str, os.PathLike, mapping or ResolvedConfig, optional
        The configuration of the search: the path of a TOML file, a mapping
        with the same tables (``{"gp": {"gp_sigma2": 1e-4}}``), or the
        ``config`` of an earlier result. A file or a mapping sets the keys of
        the ``gp`` table that ``gprd`` applies to a dimer, which
        ``gpr_optim._config.DIMER_KEYS`` lists: the three variances, the
        model profile, the profiling switches, the optimiser limits and the
        ScaLAPACK grid. Any other key, and a binary Cap'n Proto file, raise
        :class:`~gpr_optim.errors.InvalidArgumentError`. Its values replace
        the defaults above; a keyword argument that you pass replaces the
        values of the configuration. A key that the configuration leaves out
        keeps the default above. A file or a mapping needs a build with
        Cap'n Proto support. The result records the settings it ran with in
        ``result.config``. See :mod:`gpr_optim._config`.
    **options
        Any other keyword of :class:`GPDimer` (for example
        ``convergence_force_norm``). An unknown name raises
        :class:`~gpr_optim.errors.InvalidArgumentError`.

    Returns
    -------
    DimerResult

    Raises
    ------
    InvalidArgumentError
        For an argument the search cannot use, among them an unknown
        ``preset`` or ``model_profile``.
    UnsupportedError
        For a ``config`` file or mapping in a build without Cap'n Proto
        support.
    """
    from gpr_optim._core import canonical_dimer_parameters
    from gpr_optim.baker_board import resolve_model_profile
    from gpr_optim.dimer import GPDimer

    for old, new in (("orient", "mode"), ("oracle", "calculator")):
        if old in options:
            raise InvalidArgumentError(
                f"dimer() takes {new}=, not {old}=; the name is the same in neb()"
            )
    chosen = _preset_arguments(preset, band=False)
    loaded = _config.load(config, "dimer")
    library = canonical_dimer_parameters(0)
    fmax = _check_fmax(_pick("fmax", fmax, chosen, loaded, library["T_dimer"]))
    steps = _check_steps(_pick("steps", steps, chosen, loaded, library["num_bigiter"]))
    seed = int(_pick("seed", seed, chosen, loaded, DEFAULT_SEED))
    model_profile = _pick("model_profile", model_profile, chosen, loaded, None)
    if model_profile is not None:
        resolve_model_profile(model_profile)
    max_oracle_calls = _pick("max_oracle_calls", max_oracle_calls, chosen, loaded, None)
    max_wall_seconds = _pick("max_wall_seconds", max_wall_seconds, chosen, loaded, None)
    if (
        loaded is not None
        and "convergence_force_norm" in loaded.values
        and "convergence_force_norm" not in options
    ):
        options = {
            **options,
            "convergence_force_norm": loaded.values["convergence_force_norm"],
        }
    if max_oracle_calls is not None and (
        isinstance(max_oracle_calls, bool) or int(max_oracle_calls) < 1
    ):
        raise InvalidArgumentError(
            f"max_oracle_calls must be a positive integer; got {max_oracle_calls!r}"
        )

    if isinstance(start, NEBResult):
        band = start
        calculator = calculator if calculator is not None else band.calculator
        gp = gp if gp is not None else band.gp
        if mode is None and towards is None:
            mode = band.tangent
        start = band.saddle
    elif isinstance(start, DimerResult):
        calculator = calculator if calculator is not None else start.calculator
        gp = gp if gp is not None else start.gp
        start = start.atoms
    if calculator is None:
        calculator = _geometry_calc(start)

    atoms = as_atoms(start, argument="start", species=species, cell=cell, pbc=pbc)
    calculator = _resolve_calculator(calculator, [], "dimer()")
    fixed = fixed_atom_indices(atoms)
    if len(fixed) >= len(atoms):
        raise InvalidArgumentError(
            "every atom of start is fixed, so the dimer has nothing to move; "
            "remove some FixAtoms constraints"
        )
    moving = np.setdiff1d(np.arange(len(atoms)), fixed).astype(int)
    orient = _initial_mode(mode, towards, atoms, moving, species)
    gp = _resolve_gp(gp)
    if observations is not None:
        _seed_gp(gp, observations)

    routed = _route_options(
        options,
        {"driver": GPDimer.__init__},
        "dimer()",
        own=_own_names(dimer),
    )
    driver_options = dict(routed["driver"])
    if loaded is not None:
        driver_options["parameters"] = {
            **{
                k: v
                for k, v in loaded.parameters.items()
                if k not in _DIMER_RUN_PARAMETERS
            },
            **(driver_options.get("parameters") or {}),
        }
    driver = GPDimer(
        atoms,
        oracle=calculator,
        gp=gp,
        orient=orient,
        seed=seed,
        verbose=verbose,
        model_profile=model_profile,
        logfile=logfile,
        trajectory=trajectory,
        **driver_options,
    )
    recorder = _Recorder()
    driver.attach(recorder)
    run_kwargs: dict = {"steps": steps}
    if max_oracle_calls is not None:
        run_kwargs["max_oracle_calls"] = int(max_oracle_calls)
    if max_wall_seconds is not None:
        run_kwargs["max_wall_seconds"] = float(max_wall_seconds)
    try:
        driver.run(fmax=fmax, **run_kwargs)
    finally:
        driver.close()
    result = _dimer_result(driver, calculator, gp, recorder, fmax)
    profile = _config.encode(getattr(driver, "model_profile", None))
    result.config = _config.record(
        "dimer",
        {
            "fmax": fmax,
            "steps": steps,
            "seed": int(seed),
            "model_profile": profile if isinstance(profile, str) else None,
            "convergence_force_norm": driver.convergence_force_norm,
            "max_oracle_calls": max_oracle_calls,
            "max_wall_seconds": max_wall_seconds,
        },
        {"parameters": driver.parameters_used},
        loaded,
    )
    return result


# Parameters that the one-call dimer sets from its own arguments.
_DIMER_RUN_PARAMETERS = frozenset({"T_dimer", "num_bigiter", "convergence_force_norm"})


def _scaled_mode(orientation: Any) -> np.ndarray:
    """The orientation rescaled to ``DEFAULT_MODE_NORM``, as ``mode=`` takes it."""
    mode = np.array(orientation, dtype=np.float64)
    norm = float(np.linalg.norm(mode))
    return mode * (DEFAULT_MODE_NORM / norm) if norm > 0.0 else mode


def _dimer_result(driver, calculator, gp, recorder, fmax) -> DimerResult:
    energy = float(driver.energy_eV + driver.energy_zero_level)
    atoms = _single_point(driver.atoms, energy, driver.forces)
    return DimerResult(
        converged=bool(driver.converged),
        stop_reason=str(driver.termination_reason),
        oracle_calls=int(driver.oracle_calls),
        fmax=fmax,
        gp=gp,
        calculator=calculator,
        evaluations=recorder.frames,
        elapsed_s=float(driver.elapsed_s),
        raw=driver,
        atoms=atoms,
        energy=energy,
        forces=np.array(driver.forces),
        curvature=float(driver.curvature),
        certified=bool(driver.certified),
        mode=_scaled_mode(driver.final_orient),
        initial_mode=np.array(driver.orient),
        outer_iterations=int(driver.outer_iterations),
    )


# ---------------------------------------------------------------------------
# minimisation
# ---------------------------------------------------------------------------


def _minimize_stop_reason(raw: Any, config: Any) -> str:
    if raw.converged:
        return "converged"
    if 0 < config.max_oracle_calls <= raw.oracle_calls:
        return "oracle_budget"
    if raw.total_iterations >= config.max_iter:
        return "iteration_budget"
    return "not_converged"


@_config.tracks_given
def minimize(
    start: Any,
    calculator: Any = None,
    *,
    fmax: float | None = None,
    steps: int | None = None,
    max_oracle_calls: int | None = None,
    gp: Any = None,
    species: Sequence | None = None,
    cell: Any = None,
    pbc: Any = None,
    seed: int = DEFAULT_SEED,
    verbose: bool = False,
    logfile: Any = None,
    trajectory: Any = None,
    config: Any = None,
) -> MinimizeResult:
    """GP-accelerated geometry minimisation.

    The surrogate proposes a stop and the oracle confirms it: the search
    converges when the true force at the proposed geometry is below
    ``fmax``. This wraps :func:`gpr_optim.gp_minimize`.

    Parameters
    ----------
    start : ase.Atoms, str, os.PathLike, numpy.ndarray or MinimizeResult
        Starting geometry: ``Atoms``, a structure file, or an array of
        positions in Angstrom with ``species``. A :class:`MinimizeResult`
        continues from its final geometry, with its calculator and its GP.
    calculator : ase.calculators.calculator.Calculator, optional
        The oracle. The default is the calculator attached to ``start``, or
        that of a :class:`MinimizeResult`.
    fmax : float, optional
        Force tolerance in eV/Angstrom on the norm of the whole force
        vector. The default is ``MinimizationConfig.conv_tol``, 0.005.
    steps : int, optional
        Iteration budget. The default is ``MinimizationConfig.max_iter``,
        500.
    max_oracle_calls : int, optional
        Limit on evaluations of the true potential; never exceeded.
    gp : gpr_optim.GaussianProcess, optional
        Surrogate that receives every oracle evaluation, so the result holds
        a GP trained on the run. Default a new one.
    species, cell, pbc
        For array inputs: one chemical symbol or atomic number per atom, the
        cell in Angstrom, and periodicity (default open).
    seed : int, default 42
        Random seed.
    verbose : bool, default False
        Write the C++ progress report to standard error.
    logfile, trajectory
        One line per oracle call, and a ``.con`` trajectory of every
        evaluated geometry with energy and forces.
    config : MinimizationConfig, mapping or ResolvedConfig, optional
        The full configuration of the search: a ``MinimizationConfig``, a
        flat mapping of its settings (``{"max_iter": 50}``), or the ``config``
        of an earlier result. A keyword argument that you pass beats the
        configuration, and the configuration beats the defaults above. With a
        mapping, a setting that it leaves out keeps the default above. The
        TOML and Cap'n Proto files of ``gprn`` and ``gprd`` have no
        minimisation settings, so a file path raises. The result records the
        settings it ran with in ``result.config``. See
        :mod:`gpr_optim._config`.

    Returns
    -------
    MinimizeResult
    """
    from gpr_optim._core import MinimizationConfig, gp_minimize
    from gpr_optim._observers import OracleObservers
    from gpr_optim.ase_bridge import (
        make_atoms_configuration,
        neb_oracle_from_calculator,
    )

    loaded = _config.load(config, "minimize")
    cfg = MinimizationConfig()
    if loaded is not None:
        _config.apply_attributes(cfg, loaded.attributes, skip=_config.MINIMIZE_OWNED)
    fmax = _check_fmax(_pick("fmax", fmax, {}, loaded, cfg.conv_tol))
    steps = _check_steps(_pick("steps", steps, {}, loaded, cfg.max_iter))
    seed = int(_pick("seed", seed, {}, loaded, cfg.seed))
    max_oracle_calls = _pick("max_oracle_calls", max_oracle_calls, {}, loaded, None)
    if max_oracle_calls is not None and (
        isinstance(max_oracle_calls, bool) or int(max_oracle_calls) < 1
    ):
        raise InvalidArgumentError(
            f"max_oracle_calls must be a positive integer; got {max_oracle_calls!r}"
        )
    if isinstance(start, MinimizeResult):
        calculator = calculator if calculator is not None else start.calculator
        gp = gp if gp is not None else start.gp
        start = start.atoms
    calculator = calculator if calculator is not None else _geometry_calc(start)
    atoms = as_atoms(start, argument="start", species=species, cell=cell, pbc=pbc)
    calculator = _resolve_calculator(calculator, [], "minimize()")
    fixed = fixed_atom_indices(atoms)
    if len(fixed) >= len(atoms):
        raise InvalidArgumentError(
            "every atom of start is fixed, so minimize() has nothing to move; "
            "remove some FixAtoms constraints"
        )
    gp = _resolve_gp(gp)

    cfg.conv_tol = fmax
    cfg.max_iter = steps
    if max_oracle_calls is not None:
        cfg.max_oracle_calls = int(max_oracle_calls)
    cfg.seed = int(seed)
    cfg.verbose = bool(verbose)

    observers = OracleObservers("GPMin", logfile=logfile, trajectory=trajectory)
    recorder = _Recorder()
    observers.attach(recorder)
    oracle = neb_oracle_from_calculator(atoms, calculator, gp=gp, observers=observers)
    x0 = np.asarray(atoms.get_positions(), dtype=np.float64).reshape(-1)
    atoms_cfg = make_atoms_configuration(atoms, frozen_indices=fixed)
    t0 = time.time()
    try:
        raw = gp_minimize(oracle, x0, atoms_cfg, cfg)
    finally:
        observers.close()
    elapsed = time.time() - t0
    if gp.n_observations > 0:
        gp.fit()

    final = atoms.copy()
    final.set_positions(
        np.asarray(raw.x_final, dtype=np.float64).reshape(-1, 3),
        apply_constraint=False,
    )
    forces = -np.asarray(raw.g_final, dtype=np.float64).reshape(-1, 3)
    energy = float(raw.e_final)
    record = _config.record(
        "minimize",
        {
            "fmax": fmax,
            "steps": int(cfg.max_iter),
            "seed": int(cfg.seed),
            "max_oracle_calls": int(cfg.max_oracle_calls) or None,
        },
        {"minimization": _config.attributes(cfg)},
        loaded,
    )
    return MinimizeResult(
        converged=bool(raw.converged),
        stop_reason=_minimize_stop_reason(raw, cfg),
        oracle_calls=int(raw.oracle_calls),
        fmax=fmax,
        gp=gp,
        calculator=calculator,
        evaluations=recorder.frames,
        elapsed_s=elapsed,
        raw=raw,
        atoms=_single_point(final, energy, forces),
        energy=energy,
        forces=forces,
        iterations=int(raw.total_iterations),
        energy_trajectory=list(raw.energy_trajectory),
        config=record,
    )


__all__ = [
    "DEFAULT_MODE_NORM",
    "DEFAULT_N_IMAGES",
    "DEFAULT_SEED",
    "DimerResult",
    "MinimizeResult",
    "NEBResult",
    "SearchResult",
    "dimer",
    "minimize",
    "neb",
]
