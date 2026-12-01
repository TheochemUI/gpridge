#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "click>=8.1",
#     "h5py>=3.10",
#     "numpy>=1.26",
#     "readcon-chemfiles>=0.23.2,<0.24",
#     "scipy>=1.10",
# ]
# ///
"""Inspect a gpridge NEB HDF5 band without applying convergence thresholds."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import click
import numpy as np
from scipy.spatial.distance import pdist


@dataclass(frozen=True)
class NebBand:
    image_ids: list[int]
    positions: np.ndarray
    gradients: np.ndarray
    energies: np.ndarray


def _as_json_value(value: float) -> float | None:
    if math.isfinite(value):
        return float(value)
    return None


def _numeric_image_ids(group: Any) -> list[int]:
    image_ids = sorted(int(key) for key in group.keys() if str(key).isdigit())
    if not image_ids:
        raise ValueError("HDF5 band group does not contain numeric image ids")
    return image_ids


def load_neb_band(path: Path, group_name: str) -> NebBand:
    import h5py

    with h5py.File(path, "r") as handle:
        if group_name not in handle and "path" in handle:
            # gprn --full-h5 (schema neb-band/1): 2-D rows under /path.
            images = np.asarray(handle["path/images"], dtype=float)
            n_images = images.shape[0]
            positions_2d = images.reshape(n_images, -1, 3)
            if "gradients" in handle["path"]:
                grads_2d = np.asarray(handle["path/gradients"], dtype=float).reshape(
                    positions_2d.shape
                )
            else:
                grads_2d = np.zeros_like(positions_2d)
            return NebBand(
                image_ids=list(range(n_images)),
                positions=positions_2d,
                gradients=grads_2d,
                energies=np.asarray(handle["path/energies"], dtype=float),
            )
        group = handle[group_name]
        image_ids = _numeric_image_ids(group)
        positions: list[np.ndarray] = []
        gradients: list[np.ndarray] = []
        energies: list[float] = []
        for image_id in image_ids:
            entry = group[str(image_id)]
            pos = np.asarray(entry["positions"], dtype=float).reshape(-1, 3)
            grad_data = entry.get("gradient")
            if grad_data is None:
                grad = np.zeros_like(pos)
            else:
                grad = np.asarray(grad_data, dtype=float).reshape(-1, 3)
            energy = float(np.asarray(entry["energy"], dtype=float).reshape(-1)[0])
            if grad.shape != pos.shape:
                raise ValueError(
                    f"gradient shape {grad.shape} does not match positions"
                    f" shape {pos.shape} for image {image_id}"
                )
            positions.append(pos)
            gradients.append(grad)
            energies.append(energy)
    return NebBand(
        image_ids=image_ids,
        positions=np.stack(positions),
        gradients=np.stack(gradients),
        energies=np.asarray(energies, dtype=float),
    )


def pair_indices(n_atoms: int) -> list[tuple[int, int]]:
    return list(combinations(range(n_atoms), 2))


def pair_distance_matrix(
    positions: np.ndarray,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    pairs = pair_indices(positions.shape[1])
    distances = np.empty((len(positions), len(pairs)))
    for image, distances_at_image in zip(positions, distances, strict=True):
        pdist(image, out=distances_at_image)
    return pairs, distances


def adjacent_cartesian_steps(positions: np.ndarray) -> np.ndarray:
    if positions.shape[0] < 2:
        return np.zeros(0, dtype=float)
    delta = np.diff(positions.reshape(positions.shape[0], -1), axis=0)
    return np.linalg.norm(delta, axis=1)


def turn_angles_deg(positions: np.ndarray) -> np.ndarray:
    flat = positions.reshape(positions.shape[0], -1)
    if flat.shape[0] < 3:
        return np.zeros(0, dtype=float)
    angles = np.full(flat.shape[0] - 2, np.nan, dtype=float)
    for i in range(1, flat.shape[0] - 1):
        left = flat[i] - flat[i - 1]
        right = flat[i + 1] - flat[i]
        denom = np.linalg.norm(left) * np.linalg.norm(right)
        if denom == 0.0:
            continue
        cos_theta = float(np.dot(left, right) / denom)
        angles[i - 1] = np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0)))
    return angles


def _max_turn_angle(image_ids: list[int], angles: np.ndarray) -> dict[str, Any] | None:
    finite = np.isfinite(angles)
    if not finite.any():
        return None
    angle_idx = int(np.nanargmax(angles))
    return {
        "image": image_ids[angle_idx + 1],
        "angle_deg": float(angles[angle_idx]),
    }


def _max_pair_jump(
    image_ids: list[int], pairs: list[tuple[int, int]], distances: np.ndarray
) -> dict[str, Any] | None:
    if distances.shape[0] < 2 or distances.shape[1] == 0:
        return None
    jumps = np.abs(np.diff(distances, axis=0))
    gap_idx, pair_idx = np.unravel_index(int(np.argmax(jumps)), jumps.shape)
    pair = pairs[pair_idx]
    return {
        "between_images": [image_ids[gap_idx], image_ids[gap_idx + 1]],
        "pair": [pair[0], pair[1]],
        "delta_A": float(jumps[gap_idx, pair_idx]),
        "before_A": float(distances[gap_idx, pair_idx]),
        "after_A": float(distances[gap_idx + 1, pair_idx]),
    }


def summarize_band(band: NebBand) -> dict[str, Any]:
    if band.positions.ndim != 3 or band.positions.shape[2] != 3:
        raise ValueError("positions must have shape (n_images, n_atoms, 3)")
    if band.gradients.shape != band.positions.shape:
        raise ValueError("gradients must match positions shape")
    if band.energies.shape[0] != band.positions.shape[0]:
        raise ValueError("one energy is required per image")
    pairs, distances = pair_distance_matrix(band.positions)
    angles = turn_angles_deg(band.positions)
    relative_energy = band.energies - band.energies[0]
    gradient_norms = np.linalg.norm(
        band.gradients.reshape(band.gradients.shape[0], -1), axis=1
    )
    return {
        "image_ids": [int(image_id) for image_id in band.image_ids],
        "n_images": int(band.positions.shape[0]),
        "n_atoms": int(band.positions.shape[1]),
        "energy_eV": [float(value) for value in band.energies],
        "relative_energy_eV": [float(value) for value in relative_energy],
        "gradient_norm": [float(value) for value in gradient_norms],
        "adjacent_cartesian_step_A": [
            float(value) for value in adjacent_cartesian_steps(band.positions)
        ],
        "turn_angle_deg": [_as_json_value(float(value)) for value in angles],
        "max_energy_image": int(band.image_ids[int(np.argmax(band.energies))]),
        "max_pair_distance_jump": _max_pair_jump(band.image_ids, pairs, distances),
        "max_turn_angle": _max_turn_angle(band.image_ids, angles),
    }


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _reference_frame(reference: Path):
    import readcon

    name = reference.name.lower()
    if name.endswith(".con") or name.endswith(".convel"):
        return readcon.read_con(str(reference))[0]
    return readcon.read_chemfiles(str(reference))[0]


def _symbols_from_reference(reference: Path | None, n_atoms: int) -> list[str]:
    if reference is None:
        return ["X"] * n_atoms
    symbols = [atom.symbol for atom in _reference_frame(reference).atoms]
    if len(symbols) != n_atoms:
        raise ValueError(f"reference has {len(symbols)} atoms, band contains {n_atoms}")
    return symbols


def write_band(path: Path, band: NebBand, symbols: list[str]) -> None:
    """Write the band as CON, with the frame energy and the forces.

    The HDF5 ``gradient`` column is the energy gradient, dE/dR. The
    force on each atom is the negative of that gradient, and that is
    what the forces section stores.
    """
    import readcon

    frames = []
    for image_id, energy, positions, gradients in zip(
        band.image_ids, band.energies, band.positions, band.gradients, strict=True
    ):
        atoms = [
            readcon.Atom(
                symbol,
                float(xyz[0]),
                float(xyz[1]),
                float(xyz[2]),
                atom_id=index,
                fx=float(-grad[0]),
                fy=float(-grad[1]),
                fz=float(-grad[2]),
            )
            for index, (symbol, xyz, grad) in enumerate(
                zip(symbols, positions, gradients, strict=True)
            )
        ]
        frame = readcon.ConFrame(
            cell=[0.0, 0.0, 0.0],
            angles=[90.0, 90.0, 90.0],
            atoms=atoms,
        )
        frame.set_energy(float(energy))
        frame.set_neb_bead(int(image_id))
        frames.append(frame)
    readcon.write_con(str(path), frames)


def write_reports(
    band: NebBand,
    out_dir: Path,
    reference: Path | None = None,
    write_con_file: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_band(band)
    (out_dir / "band_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_csv(
        out_dir / "energy_profile.csv",
        ["image", "energy_eV", "relative_energy_eV", "gradient_norm"],
        [
            [
                image_id,
                energy,
                relative,
                gradient_norm,
            ]
            for image_id, energy, relative, gradient_norm in zip(
                summary["image_ids"],
                summary["energy_eV"],
                summary["relative_energy_eV"],
                summary["gradient_norm"],
                strict=True,
            )
        ],
    )
    steps = adjacent_cartesian_steps(band.positions)
    _write_csv(
        out_dir / "adjacent_steps.csv",
        ["from_image", "to_image", "cartesian_step_A"],
        [
            [band.image_ids[i], band.image_ids[i + 1], float(step)]
            for i, step in enumerate(steps)
        ],
    )
    angles = turn_angles_deg(band.positions)
    _write_csv(
        out_dir / "turn_angles.csv",
        ["image", "turn_angle_deg"],
        [
            [band.image_ids[i + 1], _as_json_value(float(angle))]
            for i, angle in enumerate(angles)
        ],
    )
    pairs, distances = pair_distance_matrix(band.positions)
    pair_rows: list[list[Any]] = []
    if distances.shape[0] >= 2:
        jumps = np.diff(distances, axis=0)
        for gap_idx in range(jumps.shape[0]):
            for pair_idx, (i, j) in enumerate(pairs):
                pair_rows.append(
                    [
                        band.image_ids[gap_idx],
                        band.image_ids[gap_idx + 1],
                        i,
                        j,
                        float(jumps[gap_idx, pair_idx]),
                        float(abs(jumps[gap_idx, pair_idx])),
                        float(distances[gap_idx, pair_idx]),
                        float(distances[gap_idx + 1, pair_idx]),
                    ]
                )
    _write_csv(
        out_dir / "pair_distance_jumps.csv",
        [
            "from_image",
            "to_image",
            "atom_i",
            "atom_j",
            "signed_delta_A",
            "abs_delta_A",
            "before_A",
            "after_A",
        ],
        pair_rows,
    )
    if write_con_file:
        symbols = _symbols_from_reference(reference, band.positions.shape[1])
        write_band(out_dir / "band.con", band, symbols)
    return summary


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--h5", "h5_path", type=click.Path(path_type=Path), required=True)
@click.option("--group", default="converged", show_default=True)
@click.option("--out-dir", type=click.Path(path_type=Path), required=True)
@click.option("--reference", type=click.Path(path_type=Path), default=None)
@click.option("--write-con/--no-write-con", default=True, show_default=True)
def main(
    h5_path: Path,
    group: str,
    out_dir: Path,
    reference: Path | None,
    write_con: bool,
) -> None:
    band = load_neb_band(h5_path, group)
    summary = write_reports(band, out_dir, reference, write_con)
    click.echo(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
