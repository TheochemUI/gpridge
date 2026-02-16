"""ASV benchmarks for GPR core operations via Python bindings."""

import numpy as np

import gpr_optim
from gpr_optim._core import _validate_parameters


class TimeObservationCreation:
    """Benchmark Observation object creation and field assignment."""

    params = [1, 10, 50]
    param_names = ["n_atoms"]

    def setup(self, n_atoms):
        D = 3 * n_atoms
        self.R = np.random.randn(5, D)
        self.E = np.random.randn(5, 1)
        self.G = np.random.randn(5, D)

    def time_create_and_assign(self, n_atoms):
        obs = gpr_optim.Observation()
        obs.R = self.R
        obs.E = self.E
        obs.G = self.G


class TimeAtomsConfigInit:
    """Benchmark AtomsConfiguration initialization with varying system sizes."""

    params = [2, 10, 50]
    param_names = ["n_atoms"]

    def setup(self, n_atoms):
        D = 3 * n_atoms
        self.cfg = gpr_optim.AtomsConfiguration()
        self.cfg.positions = np.random.randn(1, D)
        frozen = np.zeros(n_atoms, dtype=np.uint8)
        frozen[n_atoms // 2 :] = 1
        self.cfg.is_frozen = frozen.reshape(1, -1)
        self.cfg.id = np.arange(n_atoms, dtype=np.uint32).reshape(1, -1)
        self.cfg.atomic_nrs = np.full((1, n_atoms), 29, dtype=np.int32)
        self.atom_types = np.zeros(n_atoms, dtype=np.uint32)
        n_moving = np.sum(frozen == 0)
        self.R_init = np.random.randn(1, 3 * n_moving)

    def time_initialize(self, n_atoms):
        cfg = gpr_optim.AtomsConfiguration()
        cfg.positions = self.cfg.positions.copy()
        cfg.is_frozen = np.asarray(self.cfg.is_frozen).copy()
        cfg.id = np.asarray(self.cfg.id).copy()
        cfg.atomic_nrs = np.asarray(self.cfg.atomic_nrs).copy()
        gpr_optim.initialize_atoms_config(
            cfg, self.atom_types, self.R_init, 5.0, 1
        )


class TimeValidateParameters:
    """Benchmark parameter validation overhead."""

    def setup(self):
        self.params = gpr_optim.default_parameters()

    def time_validate_defaults(self):
        _validate_parameters(self.params)


class TimePotentialWrapper:
    """Benchmark force evaluation through the PotentialWrapper."""

    params = [2, 10, 50]
    param_names = ["n_atoms"]

    def setup(self, n_atoms):
        from gpr_optim._core import _test_force_call

        self._test_force_call = _test_force_call

        def harmonic(positions, atomic_numbers, forces, box):
            pos = np.asarray(positions)
            forces[:] = -0.1 * pos
            return float(0.05 * np.sum(pos**2))

        self.pot = gpr_optim.PotentialWrapper(harmonic)
        self.positions = np.random.randn(n_atoms, 3)
        self.atnrs = np.full(n_atoms, 29, dtype=np.int32)
        self.box = np.diag([10.0, 10.0, 10.0])

    def time_force_call(self, n_atoms):
        self._test_force_call(self.pot, self.positions, self.atnrs, self.box)
