import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
INSPECT_NEB_BAND = ROOT / "scripts/inspect_neb_band.py"


def _load_inspector() -> ModuleType:
    spec = importlib.util.spec_from_file_location("inspect_neb_band", INSPECT_NEB_BAND)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_band_summary_reports_pair_jumps_without_image_count_thresholds(tmp_path):
    inspector = _load_inspector()
    del tmp_path
    positions = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
        ]
    )
    band = inspector.NebBand(
        image_ids=[0, 1, 2],
        positions=positions,
        gradients=np.zeros_like(positions),
        energies=np.array([0.0, 2.0, 1.0]),
    )
    summary = inspector.summarize_band(band)

    assert summary["image_ids"] == [0, 1, 2]
    assert summary["relative_energy_eV"] == [0.0, 2.0, 1.0]
    assert summary["max_energy_image"] == 1
    assert summary["max_pair_distance_jump"]["pair"] == [0, 1]
    assert summary["max_pair_distance_jump"]["between_images"] == [1, 2]
    assert summary["max_pair_distance_jump"]["delta_A"] == 2.0


def test_band_summary_reports_cartesian_turn_angles(tmp_path):
    inspector = _load_inspector()
    del tmp_path
    positions = np.array(
        [
            [[0.0, 0.0, 0.0]],
            [[1.0, 0.0, 0.0]],
            [[1.0, 1.0, 0.0]],
        ]
    )
    band = inspector.NebBand(
        image_ids=[0, 1, 2],
        positions=positions,
        gradients=np.zeros_like(positions),
        energies=np.array([0.0, 1.0, 0.5]),
    )
    summary = inspector.summarize_band(band)

    assert summary["adjacent_cartesian_step_A"] == [1.0, 1.0]
    assert summary["turn_angle_deg"] == [90.0]
    assert summary["max_turn_angle"]["image"] == 1
    assert summary["max_turn_angle"]["angle_deg"] == 90.0


def test_load_reads_the_full_band_layout(tmp_path):
    import pytest

    h5py = pytest.importorskip("h5py")
    inspector = _load_inspector()
    path = tmp_path / "band.h5"
    images = np.arange(18, dtype=float).reshape(3, 6)
    with h5py.File(path, "w") as handle:
        handle.attrs["schema"] = "neb-band/1"
        handle["path/images"] = images
        handle["path/gradients"] = -images
        handle["path/energies"] = np.array([0.0, 1.0, 0.5])
    band = inspector.load_neb_band(path, "converged")
    assert band.image_ids == [0, 1, 2]
    assert band.positions.shape == (3, 2, 3)
    np.testing.assert_array_equal(band.gradients, -band.positions)
    np.testing.assert_array_equal(band.energies, [0.0, 1.0, 0.5])
