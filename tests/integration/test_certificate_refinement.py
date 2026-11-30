"""The driver, analyze_saddle and validate_saddle share one index verdict.

A soft positive mode inside the antisymmetric residual is not index one
until the refinement probes are part of the evidence. Schema 2 carries
those probes. Schema 1 is the central stencil, so the same probes do not
count and the mode stays unresolved. The reader makes no new oracle call.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from oracle_stencil import OracleStencilCalculator
from test_refined_saddle_index import QuarticModeCalculator
from validate_saddle import _live_refinement_evaluator, analyze_saddle, main


def _atoms():
    atoms = Atoms(
        "H3",
        positions=[[0, 0, 0], [1, 0, 0], [0.2, 0.9, 0]],
        cell=[12, 12, 12],
        pbc=False,
    )
    atoms.calc = QuarticModeCalculator(atoms, 0.01)
    return atoms


def _central_stencil(atoms, displacement=0.01):
    center = atoms.positions.ravel().copy()
    points = [center.copy()]
    gradients = [-atoms.get_forces().ravel().copy()]
    energies = [float(atoms.get_potential_energy())]
    for axis in np.eye(center.size):
        for sign in (1.0, -1.0):
            atoms.set_positions((center + sign * displacement * axis).reshape(-1, 3))
            points.append(atoms.positions.ravel().copy())
            gradients.append(-atoms.get_forces().ravel().copy())
            energies.append(float(atoms.get_potential_energy()))
    atoms.set_positions(center.reshape(-1, 3))
    return {
        "schema_version": 1,
        "complete": True,
        "displacement_A": displacement,
        "wall_s": 0.1,
        "oracle_calls": len(points),
        "atomic_numbers": atoms.numbers.tolist(),
        "cell_A": atoms.cell.array.ravel().tolist(),
        "positions_A": np.asarray(points).tolist(),
        "energies_eV": energies,
        "gradients_eV_per_A": np.asarray(gradients).tolist(),
    }


def test_driver_analysis_and_validator_agree_on_stored_probes(
    tmp_path, monkeypatch, capsys
):
    atoms = _atoms()
    coarse = analyze_saddle(atoms)
    assert coarse["n_imaginary"] == 1
    assert coarse["n_unresolved_vibrational_modes"] >= 1
    assert coarse["stencil_resolution_eV_per_A2_amu"] > 0.0
    assert not coarse["is_first_order_saddle"]

    # The CLI path: one evaluator shared with the driver's refinement.
    live = analyze_saddle(atoms, refinement_evaluator=_live_refinement_evaluator(atoms))
    assert live["is_first_order_saddle"]
    assert live["n_imaginary"] == 1
    assert live["n_unresolved_vibrational_modes"] == 0
    bounds = live["index_refinement"]
    assert bounds["positive_lower_bound"] > 0
    assert bounds["negative_upper_bound"] < 0

    retained = []

    def record(positions):
        rows = []
        center = atoms.positions.copy()
        for point in np.asarray(positions, dtype=float):
            atoms.set_positions(point.reshape(-1, 3))
            retained.append(atoms.positions.ravel().copy())
            rows.append(-atoms.get_forces().ravel().copy())
        atoms.set_positions(center)
        return np.asarray(rows, dtype=float)

    atoms.set_positions([[0, 0, 0], [1, 0, 0], [0.2, 0.9, 0]])
    recorded = analyze_saddle(atoms, refinement_evaluator=record)
    assert recorded["is_first_order_saddle"] == live["is_first_order_saddle"]
    assert len(retained) == recorded["index_refinement"]["measurements"]
    probes = np.asarray(retained, dtype=float).copy()

    def gradients_of(points):
        rows = []
        center = atoms.positions.copy()
        for point in points:
            atoms.set_positions(np.asarray(point).reshape(-1, 3))
            rows.append(-atoms.get_forces().ravel().copy())
        atoms.set_positions(center)
        return np.asarray(rows, dtype=float)

    atoms.set_positions([[0, 0, 0], [1, 0, 0], [0.2, 0.9, 0]])
    stencil = _central_stencil(atoms)
    stencil["schema_version"] = 2
    stencil["refinement"] = {
        "positions_A": probes.tolist(),
        "gradients_eV_per_A": gradients_of(probes).tolist(),
        "negative_upper": bounds["negative_upper_bound"],
        "positive_lower": bounds["positive_lower_bound"],
        "negative_pair_upper": bounds["negative_pair_upper_bound"],
        "first_order": True,
        "higher_order": False,
    }
    path = tmp_path / "oracle-stencil.json"
    path.write_text(json.dumps(stencil))
    stored = OracleStencilCalculator(path)
    assert stored.schema_version == 2
    assert stored.refinement["first_order"] is True

    monkeypatch.setattr(sys, "argv", ["validate_saddle", "--oracle-stencil", str(path)])
    assert main() == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["is_first_order_saddle"] is True
    assert verdict["n_imaginary"] == 1
    assert verdict["n_unresolved_vibrational_modes"] == 0
    assert verdict["oracle_stencil"]["additional_oracle_calls"] == 0

    # Schema 1 is the central stencil. The same probes are not evidence there.
    legacy = dict(stencil)
    legacy["schema_version"] = 1
    legacy_path = tmp_path / "schema1.json"
    legacy_path.write_text(json.dumps(legacy))
    ignored = OracleStencilCalculator(legacy_path)
    assert ignored.schema_version == 1
    assert ignored.refinement is None
    monkeypatch.setattr(
        sys, "argv", ["validate_saddle", "--oracle-stencil", str(legacy_path)]
    )
    assert main() == 0
    legacy_verdict = json.loads(capsys.readouterr().out)
    assert legacy_verdict["n_imaginary"] == 1
    assert legacy_verdict["n_unresolved_vibrational_modes"] >= 1
    assert legacy_verdict["is_first_order_saddle"] is False
    assert legacy_verdict["oracle_stencil"]["additional_oracle_calls"] == 0

    # Before the probes are stored, the same central stencil is refused.
    bare_stencil = dict(stencil)
    bare_stencil["schema_version"] = 1
    del bare_stencil["refinement"]
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps(bare_stencil))
    monkeypatch.setattr(sys, "argv", ["validate_saddle", "--oracle-stencil", str(bare)])
    assert main() == 0
    refused = json.loads(capsys.readouterr().out)
    assert refused["n_imaginary"] == 1
    assert refused["n_unresolved_vibrational_modes"] >= 1
    assert refused["is_first_order_saddle"] is False
    assert refused["oracle_stencil"]["additional_oracle_calls"] == 0

    unknown = dict(stencil)
    unknown["schema_version"] = 4
    unknown_path = tmp_path / "schema4.json"
    unknown_path.write_text(json.dumps(unknown))
    with pytest.raises(ValueError, match="unsupported"):
        OracleStencilCalculator(unknown_path)
