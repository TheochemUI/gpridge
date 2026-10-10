import importlib.util
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "route2_directional_rank_gate.py"


def load_module():
    spec = importlib.util.spec_from_file_location("route2_directional_rank_gate", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_parse_con_count_line_is_atom_counts_not_a_coordinate(tmp_path):
    """A two-component count line `216 2` is 218 atoms, not the first x."""
    count_line = "216 2"
    n_atoms = sum(int(part) for part in count_line.split())
    n_first, n_second = (int(part) for part in count_line.split())
    lines = [
        "Generated for the directional rank gate",
        "0.0000 TIME",
        "25.0 25.0 25.0",
        "90.0 90.0 90.0",
        "0 0",
        "0 0 0",
        "2",
        count_line,
        "63.546 1.00794",
        "Cu",
        "Coordinates of Component 1",
        "0.250000 1.500000 2.500000 0 0",
    ]
    lines.extend(
        f"{i:.6f} 0.000000 0.000000 0 {i}" for i in range(1, n_first)
    )
    lines.append("H")
    lines.append("Coordinates of Component 2")
    lines.extend(
        f"3.000000 4.000000 {j:.6f} 0 {n_first + j}" for j in range(n_second)
    )
    path = tmp_path / "two_component.con"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    pos = load_module().parse_con(path)

    assert pos.shape == (n_atoms, 3)
    assert pos.dtype == np.dtype(float)
    assert pos[0, 0] != 216
    assert pos[0, 0] == 0.25
    assert pos[0, 1] == 1.5
    assert pos[0, 2] == 2.5
    assert pos[-1, 0] == 3.0
    assert pos[-1, 2] == 1.0
