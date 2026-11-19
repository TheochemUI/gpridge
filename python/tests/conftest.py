"""Shared fixtures for gpr_optim tests."""

import tomllib
from pathlib import Path

import numpy as np
import pytest

import gpr_optim

CATALOGUE = Path(__file__).resolve().parents[2] / "schema" / "option_surfaces.toml"


@pytest.fixture(scope="session")
def catalogue_default():
    """Default of a gprn TOML key in the option catalogue, as a TOML scalar."""
    entries = {
        entry["key"]: entry
        for entry in tomllib.loads(CATALOGUE.read_text())["option"]
    }

    def lookup(key):
        text = entries[key]["default"].strip("`")
        try:
            return tomllib.loads(f"value = {text}")["value"]
        except tomllib.TOMLDecodeError:
            return text

    return lookup


@pytest.fixture
def simple_observation():
    """Create a minimal Observation with 1 row and D=9 (3 atoms)."""
    D = 9
    obs = gpr_optim.Observation()
    obs.R = np.zeros((1, D))
    obs.E = np.zeros((1, 1))
    obs.G = np.zeros((1, D))
    return obs


@pytest.fixture
def simple_atoms_config():
    """Create a minimal AtomsConfiguration for 3 atoms (2 moving, 1 frozen)."""
    N_atoms = 3
    D = 3 * N_atoms
    cfg = gpr_optim.AtomsConfiguration()
    cfg.positions = np.zeros((1, D))
    cfg.is_frozen = np.array([[0, 0, 1]], dtype=np.uint8)
    cfg.id = np.arange(N_atoms, dtype=np.uint32).reshape(1, -1)
    cfg.atomic_nrs = np.full((1, N_atoms), 29, dtype=np.int32)
    return cfg


@pytest.fixture
def harmonic_potential():
    """A simple harmonic potential for testing."""

    def _potential(positions, atomic_numbers, forces, box):
        pos = np.asarray(positions)
        forces[:] = -0.1 * pos
        return float(0.05 * np.sum(pos**2))

    return _potential
