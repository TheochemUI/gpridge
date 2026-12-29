#!/usr/bin/env python
"""
validate_saddle.py -- decide whether a geometry is a first-order saddle.

Computes the mass-weighted Hessian via central finite differences against a
metatomic or native UMA potential, projects out the 5 (linear) or 6 (non-linear) rigid
translation+rotation modes that sit at zero frequency for a free molecule
(Wilson F G construction + Eckart axes), diagonalizes, and reports the
surviving mode spectrum + the imaginary-frequency count.

A proper transition state has exactly one imaginary mode after projection.
No imaginary modes indicate a minimum; more than one indicates a higher-order
saddle. Soft physical modes remain part of the vibrational spectrum.

The optional --irc-step branch performs a minimum-mode-displaced
relaxation rather than a true Page-McIver IRC: it perturbs by +/- the
imaginary mode (Angstrom) and runs L-BFGS to the nearest minimum on
each side, which is sufficient to confirm that the saddle connects the
expected reactant and product basins. For a full mass-weighted IRC use
ORCA's Morokuma / extended-Morokuma driver (see references).

References (all DOIs validated via ookcite, 2026-05-25):
    - Wilson EB Jr, Decius JC, Cross PC. "Molecular Vibrations". Dover,
      reprint 1980 (original McGraw-Hill 1955). ISBN 9780486639413.
      F-G matrix / mass-weighted normal-mode analysis.
    - Eckart C. "Some Studies Concerning Rotating Axes and Polyatomic
      Molecules". Phys. Rev. 47, 552 (1935). doi:10.1103/PhysRev.47.552.
      Eckart conditions; basis used here for the trans+rot projection.
    - Henkelman G, Uberuaga BP, Jonsson H. "A climbing image nudged
      elastic band method...". J. Chem. Phys. 113, 9901 (2000).
      doi:10.1063/1.1329672. CI-NEB context that produces the chain
      whose max image is fed to this validator.
    - Henkelman G, Jonsson H. "Improved tangent estimate in the nudged
      elastic band method...". J. Chem. Phys. 113, 9978 (2000).
      doi:10.1063/1.1323224. Tangent definition used by the gpridge
      chain producing the candidate saddle.
    - Page M, McIver JW Jr. "On evaluating the reaction path
      Hamiltonian". J. Chem. Phys. 88, 922 (1988).
      doi:10.1063/1.454172. Reference algorithm if a mass-weighted IRC
      is required instead of the cheap LBFGS roll-down implemented here.
    - Ishida K, Morokuma K, Komornicki A. "The intrinsic reaction
      coordinate...". J. Chem. Phys. 66, 2153 (1977).
      doi:10.1063/1.434152. Original IRC formulation; ORCA's
      main_driver_irc.cpp implements Morokuma + extended Morokuma.

Inputs:
    --oracle-stencil native Cartesian measurements; supplies geometry, species,
                    cell, energies, and forces without loading a model
    --geometry      readcon file (.con via format readcon-con, .xyz via chemfiles)
    --model         metatomic .pt model or UMA .pt2 package path
    --uma-engine    rgpot libuma_engine shared library; selects the UMA oracle
    --displacement  per-atom Cartesian step for FD Hessian (default 0.01 A)
    --freq-tol      diagnostic threshold for soft physical frequencies
                    (default 50 cm^-1); does not change the saddle index
    --json          write a JSON report to this path (in addition to stdout)
    --irc-step      if > 0, follow the imaginary mode +/- this displacement
                    (Angstrom) and minimize, then print the resulting basin
                    energies. Default 0 = skip the MEP roll-down.

Usage:
    python scripts/validate_saddle.py --geometry sp.con --model pet-mad-s.pt
    python scripts/validate_saddle.py --geometry h5:gpr.h5:7 --model ...
    python scripts/validate_saddle.py --oracle-stencil oracle-stencil.json

The h5: scheme reads a single image from an HDF5 chain dump:
    h5:<path>:<image_index>   where the path layout exposes
    /<group>/<index>/positions and /<group>/<index>/atomic_numbers, matching
    main_neb's H5Dumper convention.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import numpy as np
from ase import Atoms
from ase.units import _e, _amu, _c

# Conversion: sqrt(eV / (A^2 * amu)) -> cm^-1.
# omega [1/s] = sqrt(k [eV/A^2] * eV->J / amu->kg) / A->m
# nu [cm^-1] = omega / (2 pi c [cm/s])
EV_PER_ANG2_AMU_TO_INV_CM = np.sqrt(_e * 1e20 / _amu) / (2.0 * np.pi * _c * 100.0)


def _con_io():
    import sys
    from pathlib import Path

    here = Path(__file__).resolve()
    folder = None
    for parent in here.parents:
        if (parent / "con_io.py").is_file():
            folder = parent
            break
        nested = parent / "scripts" / "con_io.py"
        if nested.is_file():
            folder = nested.parent
            break
    if folder is None:
        raise ImportError("scripts/con_io.py was not found")
    text = str(folder)
    if text not in sys.path:
        sys.path.insert(0, text)
    import con_io

    return con_io


def load_geometry(spec: str, reference: str | None = None) -> Atoms:
    if spec.startswith("h5:"):
        import h5py  # imported lazily so non-h5 paths don't need it

        parts = spec.split(":")
        if len(parts) < 3:
            raise SystemExit("h5 spec format: h5:<path>:<image_idx>[:<group>]")
        path = parts[1]
        idx = int(parts[2])
        group = parts[3] if len(parts) > 3 else None
        with h5py.File(path, "r") as f:
            if group is None:
                group = "converged" if "converged" in f else list(f.keys())[0]
            g = f[group]
            entry = g[str(idx)]
            positions = np.array(entry["positions"][:]).reshape(-1, 3)
        # gpridge H5Dumper stores only positions/energy/gradient. The
        # species + cell come from --reference (typically the reactant
        # .con of the same cell).
        if reference is None:
            raise SystemExit(
                "h5: geometries need --reference <reactant.con or sp.con>"
                " to supply atomic species + simulation cell"
            )
        atoms = _con_io().read_structure(reference)
        if len(atoms) != positions.shape[0]:
            raise SystemExit(
                f"atom-count mismatch: reference has {len(atoms)} atoms,"
                f" h5 image has {positions.shape[0]}"
            )
        atoms.set_positions(positions)
        return atoms
    return _con_io().read_structure(spec)


def attach_metatomic(atoms: Atoms, model_path: str) -> Atoms:
    from metatomic.torch.ase_calculator import MetatomicCalculator

    atoms.calc = MetatomicCalculator(model=model_path, device="cpu")
    return atoms


def hessian_columns_from_directions(
    positions: np.ndarray,
    gradient: np.ndarray,
    directions: np.ndarray,
    actions: np.ndarray,
) -> np.ndarray:
    """Cartesian Hessian columns of a stencil along orthonormal directions.

    `directions` holds one direction per row and `actions` the central
    difference of the gradient along each, one per column. A complete set is
    the measurement itself. Otherwise the removed rigid columns follow from
    invariance, as the driver rebuilds them: translations have zero action and
    a rotation about the centroid acts as the rotated gradient,
    H (w x r) = w x g. Rotations are restored when more than translations
    were removed.
    """
    dimension = positions.size
    count = directions.shape[0]
    if count == dimension:
        return actions @ directions
    if np.all((directions == 0.0) | (directions == 1.0)) and np.all(
        directions.sum(axis=1) == 1.0
    ):
        raise ValueError(
            "stencil directions are the moving coordinates of a geometry "
            "with frozen atoms; this analysis treats every atom as free"
        )
    rigid = 6 if dimension - count > 3 else 3
    basis = np.zeros((dimension, count + rigid))
    acted = np.zeros_like(basis)
    basis[:, :count] = directions.T
    acted[:, :count] = actions
    points = positions.reshape(-1, 3)
    relative = points - points.mean(axis=0)
    rows = gradient.reshape(-1, 3)
    for axis in range(3):
        translation = np.zeros_like(points)
        translation[:, axis] = 1.0
        basis[:, count + axis] = translation.ravel()
        if rigid == 6:
            generator = np.eye(3)[axis]
            basis[:, count + 3 + axis] = np.cross(generator, relative).ravel()
            acted[:, count + 3 + axis] = np.cross(generator, rows).ravel()
    norms = np.linalg.norm(basis[:, count:], axis=0)
    scale = np.where(norms > 0.0, norms, 1.0)
    basis[:, count:] /= scale
    acted[:, count:] /= scale
    coefficients = np.linalg.lstsq(basis, np.eye(dimension), rcond=None)[0]
    return acted @ coefficients


@contextmanager
def _restore_geometry(atoms: Atoms):
    """Return every probe to the starting geometry, even on a calculator error."""
    origin = atoms.get_positions().copy()
    try:
        yield origin
    finally:
        atoms.set_positions(origin)


def central_difference_stencil(
    atoms: Atoms, h: float, directions: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    """Mass-weighted Hessian in eV/(A^2 * amu) via central FD on forces.

    The stencil runs along the Cartesian axes, or along the orthonormal rows
    of `directions` (a stored schema 3 stencil); the Cartesian matrix is then
    rebuilt with hessian_columns_from_directions.

    Returns the symmetrized Hessian and an empirical resolution diagnostic:
    the spectral norm of the antisymmetric part of the measured matrix, on
    the block measured_basis spans when the rigid columns were rebuilt.
    This detects asymmetric measurement or truncation error; it does not
    bound symmetric error. Eigenvalues inside this scale remain unresolved.
    """
    n = len(atoms)
    if directions is None:
        directions = np.eye(3 * n)
    actions = np.zeros((3 * n, directions.shape[0]))
    with _restore_geometry(atoms) as pos0:
        for k, direction in enumerate(directions):
            atoms.set_positions(pos0 + h * direction.reshape(n, 3))
            f_plus = -atoms.get_forces().ravel()
            atoms.set_positions(pos0 - h * direction.reshape(n, 3))
            f_minus = -atoms.get_forces().ravel()
            actions[:, k] = (f_plus - f_minus) / (2.0 * h)
    gradient = -atoms.get_forces().ravel() if directions.shape[0] < 3 * n else None
    H = hessian_columns_from_directions(pos0.ravel(), gradient, directions, actions)
    return _weight_columns(atoms, H, directions)


def _weight_columns(atoms, H, directions=None):
    """Mass-weight the raw columns before measuring their antisymmetry."""
    n = len(atoms)
    H = np.asarray(H, dtype=float)
    if H.shape != (3 * n, 3 * n) or not np.all(np.isfinite(H)):
        raise ValueError("expected finite Cartesian Hessian columns of shape (3N, 3N)")
    masses = np.repeat(atoms.get_masses(), 3)
    M_inv_sqrt = 1.0 / np.sqrt(masses)
    weight = np.outer(M_inv_sqrt, M_inv_sqrt)
    antisymmetric = 0.5 * (H - H.T) * weight
    if directions is not None and directions.shape[0] < 3 * n:
        block = measured_basis(atoms, directions)
        antisymmetric = block.T @ antisymmetric @ block
    resolution = float(np.linalg.norm(antisymmetric, 2)) if H.size else 0.0
    return 0.5 * (H + H.T) * weight, resolution


def measured_basis(atoms: Atoms, directions: np.ndarray) -> np.ndarray:
    """Orthonormal mass-weighted image sqrt(M) D^T of stencil directions.

    The block of the mass-weighted Hessian on this image reads only the
    measured columns. For the vibrational directions of a free molecule it
    spans the vibrational complement.
    """
    root = np.sqrt(np.repeat(atoms.get_masses(), 3))
    basis, _ = np.linalg.qr(root[:, None] * directions.T)
    return basis


def central_difference_hessian(atoms: Atoms, h: float) -> np.ndarray:
    """Mass-weighted Hessian in eV/(A^2 * amu) via central FD on forces."""
    return central_difference_stencil(atoms, h)[0]


def rigid_motion_basis(atoms: Atoms) -> np.ndarray:
    """Mass-weighted translations and rotations as six row vectors."""
    n = len(atoms)
    masses = atoms.get_masses()
    sqrt_m = np.sqrt(masses)
    com = (masses[:, None] * atoms.get_positions()).sum(axis=0) / masses.sum()
    R = atoms.get_positions() - com

    basis = np.zeros((6, 3 * n))
    # Translations (mass-weighted).
    for k in range(3):
        for i in range(n):
            basis[k, 3 * i + k] = sqrt_m[i]
    # Rotations: r x e_k, mass-weighted.
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1.0
        cross = np.cross(R, e)
        for i in range(n):
            basis[3 + k, 3 * i : 3 * i + 3] = sqrt_m[i] * cross[i]

    return basis


def vibrational_basis(atoms: Atoms) -> np.ndarray:
    """Orthonormal complement of mass-weighted rigid translations and rotations.

    The complement has 3N-6 columns for a nonlinear molecule, 3N-5 for a
    linear molecule, and no columns for an isolated atom. Its dimension
    depends on geometry, independently of the Hessian spectrum.
    """
    # Full U supplies the orthogonal complement even when 3N exceeds six.
    Q, S, _ = np.linalg.svd(rigid_motion_basis(atoms).T, full_matrices=True)
    rank = int(np.count_nonzero(S > 1e-8))
    return Q[:, rank:]


def projector_rigid(atoms: Atoms) -> np.ndarray:
    """Wilson projector onto the mass-weighted vibrational subspace."""
    Q, S, _ = np.linalg.svd(rigid_motion_basis(atoms).T, full_matrices=False)
    Q = Q[:, S > 1e-8]
    return np.eye(3 * len(atoms)) - Q @ Q.T


def rotated_positive_comparison(block, errors, coupling, tail, allowance):
    """Transport the error envelope through a weak-block congruence.

    Absolute rotation entries bound every uncertain product. A Gram defect
    below one guarantees invertibility and converts the congruence bound
    to a bound in the input coordinates, including rounding allowance.
    """
    weak = len(block)
    dimension = weak + len(tail)
    _, rotation = np.linalg.eigh(block)
    magnitude = np.abs(rotation)
    transformed = rotation.T @ block @ rotation
    symmetric = 0.5 * (transformed + transformed.T)
    envelope = magnitude.T @ errors @ magnitude
    cross = coupling @ magnitude
    comparison = np.zeros((dimension, dimension))
    comparison[:weak, :weak] = -np.abs(symmetric) - envelope
    comparison[np.arange(weak), np.arange(weak)] = np.diag(symmetric) - np.diag(
        envelope
    )
    comparison[weak:, :weak] = -cross
    comparison[:weak, weak:] = -cross.T
    comparison[np.arange(weak, dimension), np.arange(weak, dimension)] = tail
    roundoff = 64 * np.finfo(float).eps * dimension
    gram_defect = np.linalg.norm(rotation.T @ rotation - np.eye(weak)) + (
        roundoff * np.linalg.norm(magnitude) ** 2
    )
    scale = (
        np.linalg.norm(magnitude.T @ (np.abs(block) + errors) @ magnitude)
        + np.linalg.norm(cross)
        + np.linalg.norm(comparison)
    )
    rotated_allowance = (1 + gram_defect) * allowance + roundoff * scale
    bound = float("-inf")
    if gram_defect < 1 and np.isfinite(comparison).all():
        bound = float(np.linalg.eigvalsh(comparison)[0] - rotated_allowance)
        bound /= 1 + gram_defect if bound >= 0 else 1 - gram_defect
    return {
        "positive_lower_bound": bound,
        "comparison_matrix": comparison.tolist(),
        "rotation": rotation.tolist(),
        "roundoff_allowance": float(rotated_allowance),
        "gram_defect": float(gram_defect),
    }


def refined_positive_complement(
    atoms, curvatures, modes, resolution, step, evaluate, minimum_weak=0
):
    """Bound one negative direction and the complete positive restriction.

    The bound is conditional on empirical finite-difference error envelopes.
    Every unresolved mode is refined; the remaining complete measured block
    retains its common Loewner lower bound. No surrogate action is used.
    """
    dimension = len(curvatures)
    weak = int(np.count_nonzero(curvatures[1:] <= resolution))
    if dimension == 0:
        return None
    weak = max(weak, min(minimum_weak, dimension - 1))
    refine_lowest = abs(curvatures[0]) <= resolution
    if (weak == 0 and not refine_lowest) or curvatures[0] > resolution:
        return None
    root_mass = np.sqrt(np.repeat(atoms.get_masses(), 3))
    positive_modes = modes[:, 1 : weak + 1]
    indices = np.arange(0 if refine_lowest else 1, weak + 1)
    cartesian = modes[:, indices] / root_mass[:, None]
    norms = np.linalg.norm(cartesian, axis=0)
    directions = cartesian / norms
    center = atoms.positions.ravel()
    offsets = (
        step * directions.T[:, None, :] * np.array([1, -1, 0.5, -0.5])[None, :, None]
    )
    positions = center + offsets.reshape(-1, center.size)
    gradients = np.asarray(evaluate(positions), dtype=float)
    if gradients.shape != positions.shape or not np.isfinite(gradients).all():
        raise ValueError("invalid measured gradients in index refinement")
    coarse = ((gradients[::4] - gradients[1::4]) / (2 * step)).T
    fine = ((gradients[2::4] - gradients[3::4]) / step).T
    all_action = ((4 * fine - coarse) / 3) * norms / root_mass[:, None]
    all_truncation = ((coarse - fine) / 3) * norms / root_mass[:, None]
    action = all_action[:, int(refine_lowest) :]
    truncation = all_truncation[:, int(refine_lowest) :]
    projected = positive_modes.T @ action
    symmetric = 0.5 * (projected + projected.T)
    projected_error = positive_modes.T @ truncation
    errors = 0.5 * (np.abs(projected_error) + np.abs(projected_error.T)) + np.abs(
        0.5 * (projected - projected.T)
    )
    comparison = np.zeros((dimension - 1, dimension - 1))
    comparison[:weak, :weak] = -np.abs(symmetric) - errors
    comparison[np.arange(weak), np.arange(weak)] = np.diag(symmetric) - np.diag(errors)
    tail_modes = modes[:, weak + 1 :]
    coupling = np.abs(tail_modes.T @ action) + np.abs(tail_modes.T @ truncation)
    comparison[weak:, :weak] = -coupling
    comparison[:weak, weak:] = -coupling.T
    tail = np.arange(weak, dimension - 1)
    comparison[tail, tail] = curvatures[weak + 1 :] - resolution
    orthogonality = np.linalg.norm(modes.T @ modes - np.eye(dimension))
    allowance = (orthogonality + 64 * np.finfo(float).eps * dimension) * (
        np.linalg.norm(comparison)
        + np.linalg.norm(all_action)
        + np.linalg.norm(all_truncation)
        + np.linalg.norm(curvatures)
    )
    lower = (
        float(np.linalg.eigvalsh(comparison)[0] - allowance) if dimension > 1 else None
    )
    rotated = None
    if weak > 1 and lower <= 0:
        rotated = rotated_positive_comparison(
            symmetric, errors, coupling, curvatures[weak + 1 :] - resolution, allowance
        )
        lower = max(lower, rotated["positive_lower_bound"])
    negative_upper = float(curvatures[0] + resolution)
    if refine_lowest:
        negative_upper = float(
            modes[:, 0] @ all_action[:, 0]
            + abs(modes[:, 0] @ all_truncation[:, 0])
            + allowance
        )
    # A minimum also needs the lowest mode and its coupling to the entire
    # complementary space. Bound that coupling by the norm of its measured
    # projection plus the Richardson error envelope. The two-block Rayleigh
    # lower bound then covers every linear combination of physical modes.
    minimum_lower = minimum_error = None
    minimum_comparison = None
    if refine_lowest:
        minimum_error = float(np.linalg.norm(all_truncation) + allowance)
        lowest = float(
            modes[:, 0] @ all_action[:, 0]
            - abs(modes[:, 0] @ all_truncation[:, 0])
            - allowance
        )
        if dimension == 1:
            minimum_lower = lowest
        else:
            column = modes[:, 1:].T @ all_action[:, 0]
            error = modes[:, 1:].T @ all_truncation[:, 0]
            coupling_norm = np.linalg.norm(column) + np.linalg.norm(error) + allowance
            blocks = [[lowest, -coupling_norm], [-coupling_norm, lower]]
            minimum_lower = float(np.linalg.eigvalsh(blocks)[0] - allowance)
            # Keep the measured component of each coupling. Charging the full
            # norm to the softest mode can hide a minimum coupled to stiff modes.
            if minimum_lower <= 0 < lowest:
                full = np.empty((dimension, dimension))
                full[0, 0] = lowest
                full[0, 1:] = full[1:, 0] = -np.abs(column) - np.abs(error)
                full[1:, 1:] = comparison
                minimum_comparison = full.tolist()
                minimum_lower = max(
                    minimum_lower, float(np.linalg.eigvalsh(full)[0] - allowance)
                )
    # Symmetric completion supplies the reported frequencies and directions.
    # The separate measured bounds determine whether its index is resolved.
    nominal = np.diag(curvatures)
    projected_actions = modes.T @ all_action
    nominal[:, indices] = projected_actions
    nominal[indices, :] = projected_actions.T
    nominal[np.ix_(indices, indices)] = 0.5 * (
        projected_actions[indices, :] + projected_actions[indices, :].T
    )
    refined_curvatures, refined_rotation = np.linalg.eigh(nominal)
    # An absent weak block supplies no pair or block estimate. A missing
    # bound is distinct from a measurement and survives strict JSON output.
    weak_lower = weak_error = negative_pair_upper = None
    weak_block_lower = weak_block_error = None
    if weak and negative_upper < 0:
        values, vectors = np.linalg.eigh(symmetric)
        mode = vectors[:, 0]
        magnitude = np.abs(mode)
        weak_error = float(magnitude @ errors @ magnitude + allowance)
        weak_lower = float(values[0] - weak_error)
        weak_block_error = float(np.linalg.norm(errors) + allowance)
        if weak == dimension - 1:
            weak_block_lower = lower
        else:
            weak_block_lower = float(
                np.linalg.eigvalsh(comparison[:weak, :weak])[0] - allowance
            )
            if weak > 1 and weak_block_lower <= 0:
                weak_rotated = rotated_positive_comparison(
                    symmetric, errors, np.empty((0, weak)), np.empty(0), allowance
                )
                weak_block_lower = max(
                    weak_block_lower, weak_rotated["positive_lower_bound"]
                )
        cross_error = np.abs(modes[:, 0] @ truncation)
        cross = abs(modes[:, 0] @ (action @ mode)) + cross_error @ magnitude + allowance
        majorant = np.array([[negative_upper, cross], [cross, values[0] + weak_error]])
        negative_pair_upper = float(np.linalg.eigvalsh(majorant)[1] + allowance)
    return {
        "physical_dimension": dimension,
        "refined_directions": len(indices),
        "measurements": len(positions),
        "positive_lower_bound": lower,
        "minimum_lower_bound": minimum_lower,
        "minimum_error": minimum_error,
        "minimum_comparison_matrix": minimum_comparison,
        "negative_upper_bound": negative_upper,
        "negative_pair_upper_bound": negative_pair_upper,
        "refined_positive_modes": weak,
        "weak_lower_bound": weak_lower,
        "weak_error": weak_error,
        "weak_block_lower_bound": weak_block_lower,
        "weak_block_error": weak_block_error,
        "roundoff_allowance": float(allowance),
        "coarse_curvatures": curvatures.tolist(),
        "coarse_resolution": float(resolution),
        "directions_cartesian": directions.T.tolist(),
        "refined_positive_block": symmetric.tolist(),
        "refined_error_envelope": errors.tolist(),
        "complement_coupling_envelope": coupling.tolist(),
        "comparison_matrix": comparison.tolist(),
        "rotated_comparison": rotated,
        "refined_curvatures": refined_curvatures.tolist(),
        "refined_rotation": refined_rotation.tolist(),
    }


def _restriction_resolved(report):
    return report["physical_dimension"] == 1 or report["positive_lower_bound"] > 0


def _negative_pair(report):
    upper = report["negative_pair_upper_bound"]
    return upper is not None and upper < 0


def adaptive_positive_complement(atoms, curvatures, modes, resolution, step, evaluate):
    """Resolve a terminal uncertainty with measured, cached stencil requests."""
    cache = {}

    def measure(positions):
        keys = [tuple(point) for point in positions]
        missing = dict(
            (key, point) for key, point in zip(keys, positions) if key not in cache
        )
        if missing:
            points = np.asarray(list(missing.values()))
            gradients = np.asarray(evaluate(points), dtype=float)
            if gradients.shape != points.shape or not np.isfinite(gradients).all():
                raise ValueError("invalid measured gradients in index refinement")
            cache.update((key, row.copy()) for key, row in zip(missing, gradients))
        return np.asarray([cache[key] for key in keys])

    report = refined_positive_complement(
        atoms, curvatures, modes, resolution, step, measure
    )
    rounds = []
    while report is not None:
        weak = report["refined_positive_modes"]
        rounds.append(
            {
                "step": step,
                **{
                    key: report[key]
                    for key in (
                        "refined_positive_modes",
                        "positive_lower_bound",
                        "weak_error",
                        "weak_block_lower_bound",
                        "weak_block_error",
                        "minimum_lower_bound",
                        "minimum_error",
                        "negative_upper_bound",
                    )
                },
            }
        )
        if _negative_pair(report):
            break
        if report["negative_upper_bound"] < 0:
            if _restriction_resolved(report):
                break
            block = report["weak_block_lower_bound"]
            if block is None or not np.isfinite(block):
                break
            smaller_step = block <= 0
            error_key = "weak_block_error"
        else:
            # A positive restriction does not establish the sign of the
            # excluded direction. Reuse the half stencil to resolve that sign.
            bound = report["minimum_lower_bound"]
            if bound is None or bound > 0:
                break
            smaller_step = True
            error_key = "minimum_error"
        error = report[error_key]
        if error is None or not np.isfinite(error):
            break
        if smaller_step:
            if error_key == "minimum_error":
                # Even removing the measured truncation envelope cannot
                # close a larger gap. The mirrored coupling block contributes
                # at most twice its Frobenius norm to the comparison.
                gap = min(
                    -report["minimum_lower_bound"], report["negative_upper_bound"]
                )
                if error <= report["roundoff_allowance"] or gap > 2 * error:
                    break
            next_step = 0.5 * step
            if not next_step > 0 or next_step == step:
                break
            step = next_step
        else:
            if weak + 1 >= len(curvatures):
                break
            weak += 1
        refined = refined_positive_complement(
            atoms, curvatures, modes, resolution, step, measure, weak
        )
        if refined is None:
            break
        if smaller_step:
            next_error = refined[error_key]
            if next_error is None or not next_error < error:
                break
        report = refined
    if report is not None:
        report["measurements"] = len(cache)
        report["refinement_rounds"] = rounds
    return report


class SaddleMeasurement(NamedTuple):
    """The index report and its underlying force and vibrational spectrum."""

    report: dict
    forces: np.ndarray
    curvatures: np.ndarray
    basis: np.ndarray
    rotation: np.ndarray

    @property
    def mass_weighted_modes(self) -> np.ndarray:
        """One orthonormal row per curvature in the measured vibrational space."""
        return (self.basis @ self.rotation).T


def measure_saddle(
    atoms: Atoms,
    displacement: float = 0.01,
    frequency_tolerance: float = 50.0,
    refinement_evaluator=None,
    directions=None,
    *,
    cartesian_columns=None,
) -> SaddleMeasurement:
    """Measure the force and the spectrum used to certify the saddle index.

    `directions` are the orthonormal rows of a stored stencil; None measures
    along the Cartesian axes. For a measured endpoint, `cartesian_columns`
    holds the unsymmetrized Cartesian gradient differences at these positions
    divided by twice the displacement, in eV/angstrom squared. The centre
    and any additional mode probes still come from the calculator.
    """
    if cartesian_columns is not None and directions is not None:
        raise ValueError("a full Cartesian stencil cannot also specify directions")
    saddle_energy = float(atoms.get_potential_energy())
    forces = atoms.get_forces()
    max_force = float(np.max(np.linalg.norm(forces, axis=1)))
    force_l2 = float(np.linalg.norm(forces))

    if cartesian_columns is None:
        Hmw, stencil_resolution = central_difference_stencil(
            atoms, displacement, directions
        )
    else:
        Hmw, stencil_resolution = _weight_columns(atoms, cartesian_columns)
    basis = vibrational_basis(atoms)
    if directions is not None and directions.shape[0] < 3 * len(atoms):
        # A periodic stencil also measures the rotations; the spectrum
        # still leaves them out. Directions measured with other masses keep
        # their own image, which reads only the measured columns.
        image = measured_basis(atoms, directions)
        if np.linalg.norm(basis - image @ (image.T @ basis)) > 1e-8:
            basis = image
    Hproj = basis.T @ Hmw @ basis
    eigvals, eigvecs = np.linalg.eigh(0.5 * (Hproj + Hproj.T))
    n_dof = basis.shape[1]
    rigid_rank = 3 * len(atoms) - n_dof

    # Roundoff and stencil asymmetry provide an empirical sign-resolution
    # threshold, independent of the diagnostic soft-frequency cutoff.
    # Symmetric discretization error requires a separate accuracy assessment.
    eigenvalue_tolerance = max(
        np.finfo(float).eps * max(1, n_dof) * np.max(np.abs(eigvals), initial=0.0),
        stencil_resolution,
    )
    imag = eigvals < -eigenvalue_tolerance
    unresolved = np.abs(eigvals) <= eigenvalue_tolerance
    n_imag = int(imag.sum())
    first_order = n_imag == 1 and not np.any(unresolved)
    refinement = None
    if (
        not first_order
        and n_imag <= 1
        and np.any(unresolved)
        and refinement_evaluator is not None
    ):
        refinement = adaptive_positive_complement(
            atoms,
            eigvals,
            basis @ eigvecs,
            eigenvalue_tolerance,
            displacement,
            refinement_evaluator,
        )
        first_order = (
            refinement is not None
            and _restriction_resolved(refinement)
            and refinement["negative_upper_bound"] < 0
        )
        resolved_minimum = (
            refinement is not None
            and refinement["minimum_lower_bound"] is not None
            and refinement["minimum_lower_bound"] > 0
        )
        if first_order or resolved_minimum:
            unresolved[:] = False
            eigvals = np.asarray(refinement["refined_curvatures"])
            eigvecs = eigvecs @ np.asarray(refinement["refined_rotation"])
            Hproj = (eigvecs * eigvals) @ eigvecs.T
            imag[:] = False
            imag[0] = first_order
            n_imag = int(first_order)
    vibration_freqs = (
        np.sign(eigvals) * np.sqrt(np.abs(eigvals)) * EV_PER_ANG2_AMU_TO_INV_CM
    )
    # The basis has orthonormal columns, so the Cartesian embedding
    # basis @ Hproj @ basis.T has the reduced eigenvalues plus one exact zero
    # per rigid motion. Assembling them avoids a second eigensolve whose
    # rigid eigenvalues are rounding noise of the LAPACK build.
    full_eigvals = np.sort(np.concatenate([eigvals, np.zeros(rigid_rank)]))
    freqs = (
        np.sign(full_eigvals)
        * np.sqrt(np.abs(full_eigvals))
        * EV_PER_ANG2_AMU_TO_INV_CM
    )
    modes = (basis @ eigvecs[:, imag]) / np.sqrt(np.repeat(atoms.get_masses(), 3))[
        :, None
    ]
    modes /= np.linalg.norm(modes, axis=0)
    for column in range(n_imag):
        # The largest Cartesian component defines a reproducible mode sign.
        pivot = np.argmax(np.abs(modes[:, column]))
        if modes[pivot, column] < 0:
            modes[:, column] *= -1

    report = {
        "n_atoms": len(atoms),
        "energy_eV": saddle_energy,
        "max_force_eV_per_A": max_force,
        "force_l2_eV_per_A": force_l2,
        "n_dof": n_dof,
        "n_zero_modes_filtered_out": rigid_rank,
        "n_unresolved_vibrational_modes": int(unresolved.sum()),
        "eigenvalue_tolerance_eV_per_A2_amu": float(eigenvalue_tolerance),
        "stencil_resolution_eV_per_A2_amu": float(stencil_resolution),
        "n_soft_vibrational_modes": int(
            (np.abs(vibration_freqs) <= frequency_tolerance).sum()
        ),
        "n_imaginary_above_frequency_tolerance": int(
            (vibration_freqs < -frequency_tolerance).sum()
        ),
        "n_imaginary": n_imag,
        "index": (
            "first_order"
            if first_order
            else "unresolved"
            if np.any(unresolved)
            else "higher_order"
            if n_imag > 1
            else "not_first_order"
        ),
        "certified": bool(first_order),
        "is_first_order_saddle": bool(first_order),
        "frequencies_cm_inv": [float(x) for x in freqs],
        "smallest_5": [float(x) for x in sorted(freqs, key=lambda v: abs(v))[:5]],
        "vibrational_frequencies_cm_inv": [float(x) for x in vibration_freqs],
        "imaginary_frequencies_cm_inv": [float(x) for x in vibration_freqs[imag]],
        "imaginary_modes_cartesian": modes.T.reshape(n_imag, len(atoms), 3).tolist(),
    }
    if refinement is not None:
        report["index_refinement"] = refinement

    return SaddleMeasurement(report, forces, eigvals, basis, eigvecs)


def analyze_saddle(
    atoms: Atoms,
    displacement: float = 0.01,
    frequency_tolerance: float = 50.0,
    irc_step: float = 0.0,
    irc_force: float = 0.005,
    refinement_evaluator=None,
    directions=None,
) -> dict:
    """Evaluate force, projected Cartesian frequencies, and optional basin descents.

    `directions` are the orthonormal rows of a stored stencil; None measures
    along the Cartesian axes.
    """
    report = measure_saddle(
        atoms, displacement, frequency_tolerance, refinement_evaluator, directions
    ).report
    if irc_step > 0.0 and report["is_first_order_saddle"]:
        from ase.optimize import LBFGS

        ts_mode = np.asarray(report["imaginary_modes_cartesian"][0])
        with _restore_geometry(atoms) as ts_pos:
            for direction, label in [(+1.0, "forward"), (-1.0, "reverse")]:
                atoms.set_positions(ts_pos + direction * irc_step * ts_mode)
                opt = LBFGS(atoms, logfile=None)
                converged = opt.run(fmax=irc_force, steps=200)
                e = float(atoms.get_potential_energy())
                report.setdefault("irc", {})[label] = {
                    "energy_eV": e,
                    "delta_eV": e - report["energy_eV"],
                    "max_force_eV_per_A": float(
                        np.max(np.linalg.norm(atoms.get_forces(), axis=1))
                    ),
                    "steps": int(opt.get_number_of_steps()),
                    "converged": bool(converged),
                    "force_tolerance_eV_per_A": irc_force,
                    "positions_A": atoms.get_positions().tolist(),
                    "atomic_numbers": atoms.get_atomic_numbers().tolist(),
                }

    return report


def _live_refinement_evaluator(atoms: Atoms):
    """Measure mode probes on the same calculator the coarse stencil used."""

    def evaluate(positions):
        gradients = []
        with _restore_geometry(atoms):
            for point in np.asarray(positions, dtype=float):
                atoms.set_positions(np.asarray(point, dtype=float).reshape(-1, 3))
                gradients.append(-atoms.get_forces().ravel().copy())
        return np.asarray(gradients, dtype=float)

    return evaluate


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--geometry",
        help="ASE-readable file, or h5:<path>:<image_idx>[:<group>]",
    )
    p.add_argument(
        "--reference",
        default=None,
        help="reference geometry for h5: species + cell"
        " (typically reactant_minimized.con)",
    )
    p.add_argument("--model", help="metatomic .pt or UMA .pt2 path")
    p.add_argument(
        "--oracle-stencil",
        type=Path,
        help="native Cartesian measurements; analyze without loading the model",
    )
    p.add_argument("--uma-engine", help="rgpot libuma_engine shared library")
    p.add_argument(
        "--uma-schema",
        default=str(
            Path(__file__).resolve().parents[1]
            / "subprojects/rgpot/CppCore/rgpot/rpc/Potentials.capnp"
        ),
        help="Cap'n Proto schema containing UmaParams",
    )
    p.add_argument("--uma-charge", type=int, default=0)
    p.add_argument("--uma-spin", type=int, default=1, help="spin multiplicity")
    p.add_argument("--uma-task", default="omol")
    p.add_argument(
        "--displacement",
        type=float,
        default=0.01,
        help="FD step in Angstrom (default 0.01)",
    )
    p.add_argument(
        "--freq-tol",
        type=float,
        default=50.0,
        help="diagnose soft physical modes below this cm^-1 value (default 50); "
        "the saddle index includes them",
    )
    p.add_argument("--json", default=None, help="write JSON report to this path")
    p.add_argument(
        "--irc-step",
        type=float,
        default=0.0,
        help="if > 0, displace +/- along imaginary mode and "
        "minimize to trace the MEP basins (Angstrom)",
    )
    p.add_argument(
        "--irc-force",
        type=float,
        default=0.005,
        help="maximum atomic force for basin relaxation (eV/Angstrom)",
    )
    args = p.parse_args()

    if args.oracle_stencil:
        if args.model or args.uma_engine:
            p.error("--oracle-stencil supplies the measured energies and forces")
        if args.irc_step > 0:
            p.error(
                "--irc-step requires a live model for measurements beyond the stencil"
            )
        from oracle_stencil import OracleStencilCalculator

        calculator = OracleStencilCalculator(args.oracle_stencil)
        if calculator.displacement != args.displacement:
            p.error("--displacement must match the measured oracle stencil")
        atoms = (
            load_geometry(args.geometry, args.reference)
            if args.geometry
            else Atoms(
                numbers=calculator.numbers,
                positions=calculator.positions[0].reshape(-1, 3),
                cell=calculator.cell,
            )
        )
        calculator.attach(atoms)
    elif not args.geometry or not args.model:
        p.error("provide --geometry and --model, or --oracle-stencil")
    else:
        atoms = load_geometry(args.geometry, args.reference)

    if args.uma_engine:
        from rgpot_uma_calculator import UmaEngineCalculator

        atoms.calc = UmaEngineCalculator(
            args.model,
            args.uma_engine,
            args.uma_schema,
            charge=args.uma_charge,
            spin=args.uma_spin,
            task=args.uma_task,
        )
    elif not args.oracle_stencil:
        attach_metatomic(atoms, args.model)

    if args.oracle_stencil:
        # Stored probes only. Absent refinement stays unresolved; it does not
        # measure anything the file does not already hold.
        evaluator = calculator.stored_refinement_evaluator()
    else:
        evaluator = _live_refinement_evaluator(atoms)
    report = analyze_saddle(
        atoms,
        args.displacement,
        args.freq_tol,
        args.irc_step,
        args.irc_force,
        refinement_evaluator=evaluator,
        directions=calculator.directions if args.oracle_stencil else None,
    )
    report.update(
        geometry=args.geometry or str(args.oracle_stencil),
        model=args.model,
        potential_backend=(
            "oracle_stencil"
            if args.oracle_stencil
            else "uma"
            if args.uma_engine
            else "metatomic"
        ),
    )

    if args.oracle_stencil:
        with args.oracle_stencil.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        report["oracle_stencil"] = {
            "path": str(args.oracle_stencil),
            "sha256": checksum,
            "oracle_calls": atoms.calc.recorded_oracle_calls,
            "additional_oracle_calls": atoms.calc.oracle_calls,
            "measurements_used": atoms.calc.measurements_used,
            "measurement_wall_s": atoms.calc.wall_s,
        }

    if args.uma_engine:
        report["uma"] = {
            "engine": atoms.calc.engine,
            "charge": args.uma_charge,
            "spin": args.uma_spin,
            "task": args.uma_task,
            "oracle_calls": atoms.calc.oracle_calls,
        }
        atoms.calc.close()
    out = json.dumps(report, indent=2)
    print(out)
    if args.json:
        Path(args.json).write_text(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
