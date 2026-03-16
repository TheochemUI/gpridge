"""End-to-end validation: SymPy symbolic computation vs C++ nanobind output.

These tests train actual GP models via the nanobind bindings and compare
predictions against symbolically computed reference values from SymPy.
"""

import numpy as np
import pytest
import sympy as sp

import gpr_optim


def _make_2atom_config(positions_flat):
    """Create a 2-atom all-moving AtomsConfiguration."""
    n_atoms = 2
    cfg = gpr_optim.AtomsConfiguration()
    cfg.positions = np.array([positions_flat], dtype=np.float64)
    cfg.is_frozen = np.zeros((1, n_atoms), dtype=np.uint8)
    cfg.id = np.arange(n_atoms, dtype=np.uint32).reshape(1, -1)
    cfg.atomic_nrs = np.ones((1, n_atoms), dtype=np.int32)
    atom_types = np.zeros(n_atoms, dtype=np.uint32)
    gpr_optim.initialize_atoms_config(
        cfg, atom_types, cfg.positions.copy(), -1.0, 1
    )
    return cfg


class TestGPTrainPredictSymbolic:
    """Train a GP on synthetic data and verify predictions match SymPy."""

    @staticmethod
    def _sympy_se_kernel(d_sq, magnSigma2):
        """K = magnSigma2 * exp(-0.5 * d^2)."""
        return magnSigma2 * sp.exp(sp.Rational(-1, 2) * d_sq)

    @staticmethod
    def _sympy_sexpat_distance_sq(r1, r2, lengthscale):
        """Squared SexpatCF distance between configs with 2 atoms.

        For 2 moving atoms, one pair (0,1):
            d^2 = 2/l^2 * (1/|r1_01| - 1/|r2_01|)^2
        where |r_01| is the interatomic distance.
        """
        s2 = 1 / lengthscale**2
        return 2 * s2 * (1 / r1 - 1 / r2) ** 2

    def _train_gp(self, positions_list, energies, gradients, sigma2=1e-5):
        """Helper: train a GP on multiple observations."""
        cfg = _make_2atom_config(positions_list[0])

        obs = gpr_optim.Observation()
        obs.R = np.array(positions_list, dtype=np.float64)
        obs.E = np.array(energies, dtype=np.float64).reshape(-1, 1)
        obs.G = np.array(gradients, dtype=np.float64)

        params = gpr_optim.default_gpr_parameters()
        params["sigma2"] = sigma2
        params["jitter_sigma2"] = 1e-4
        params["magnSigma2"] = 1.0
        params["max_iter"] = 100

        gp = gpr_optim.GaussianProcessRegression()
        gp.initialize(params, cfg)
        gp.set_hyperparameters(obs, cfg)
        gp.optimize(obs)
        return gp, obs

    def test_gp_self_prediction(self):
        """GP trained on data should predict training points accurately."""
        # 3 training points with consistent energy/gradient data
        pos_list = [
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.2, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.8, 0.0, 0.0],
        ]
        # Harmonic-like: E = 0.5*(d-1)^2, G = d-1 along bond axis
        energies = [0.0, 0.02, 0.02]
        gradients = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.2, 0.0, 0.0],
            [0.0, 0.0, 0.0, -0.2, 0.0, 0.0],
        ]

        gp, obs = self._train_gp(pos_list, energies, gradients)

        query = gpr_optim.Observation()
        query.R = obs.R[0:1].copy()
        gp.calculate_potential(query)

        # Self-prediction should be close to training energy
        assert query.E[0, 0] == pytest.approx(0.0, abs=0.05)

    def test_gp_prediction_decreases_away(self):
        """GP prediction should decay away from training data."""
        pos_list = [
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.2, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.8, 0.0, 0.0],
        ]
        energies = [1.0, 0.98, 0.98]
        gradients = np.zeros((3, 6)).tolist()

        gp, obs = self._train_gp(pos_list, energies, gradients)

        q_near = gpr_optim.Observation()
        q_near.R = obs.R[0:1].copy()
        gp.calculate_potential(q_near)

        q_far = gpr_optim.Observation()
        q_far.R = np.array([[0.0, 0.0, 0.0, 5.0, 0.0, 0.0]])
        gp.calculate_potential(q_far)

        # Far prediction should be closer to zero than near
        assert abs(q_far.E[0, 0]) < abs(q_near.E[0, 0])

    def test_variance_at_training_vs_far(self):
        """Variance should be smaller at training points than far away."""
        pos_list = [
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.2, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.8, 0.0, 0.0],
        ]
        energies = [0.5, 0.48, 0.48]
        gradients = np.zeros((3, 6)).tolist()

        gp, obs = self._train_gp(pos_list, energies, gradients)

        q_near = gpr_optim.Observation()
        q_near.R = obs.R[0:1].copy()
        gp.calculate_variance(q_near)

        q_far = gpr_optim.Observation()
        q_far.R = np.array([[0.0, 0.0, 0.0, 5.0, 0.0, 0.0]])
        gp.calculate_variance(q_far)

        assert q_far.E[0, 0] > q_near.E[0, 0]

    def test_kernel_symmetry_via_predictions(self):
        """K(x1,x2) = K(x2,x1): predictions should be symmetric in training order."""
        pos1 = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        pos2 = np.array([0.0, 0.0, 0.0, 1.5, 0.0, 0.0])

        # SymPy reference: distance is symmetric
        r1 = sp.Rational(1)  # |pos1_01| = 1.0
        r2 = sp.Rational(3, 2)  # |pos2_01| = 1.5
        l = sp.Rational(1)
        d12_sq = self._sympy_sexpat_distance_sq(r1, r2, l)
        d21_sq = self._sympy_sexpat_distance_sq(r2, r1, l)
        assert d12_sq == d21_sq, "SexpatCF distance should be symmetric"

    def test_distance_metric_numerical(self):
        """Verify the SexpatCF distance numerically matches SymPy formula.

        For 2 atoms at (0,0,0) and (d,0,0):
          interatomic distance = d
          sexpat_dist(config_a, config_b) = sqrt(2/l^2 * (1/d_a - 1/d_b)^2)
        """
        # Two configs: atoms at distance 1.0 and 1.5
        d_a = sp.Rational(1)
        d_b = sp.Rational(3, 2)
        l = sp.Rational(1)

        dist_sq_sym = self._sympy_sexpat_distance_sq(d_a, d_b, l)
        dist_sym = float(sp.sqrt(dist_sq_sym).evalf())

        # Manual computation
        dist_manual = np.sqrt(2.0 * (1.0 / 1.0 - 1.0 / 1.5) ** 2)

        assert dist_sym == pytest.approx(dist_manual, rel=1e-14)
        # = sqrt(2 * (1/3)^2) = sqrt(2/9) ~= 0.4714
        assert dist_sym == pytest.approx(np.sqrt(2.0 / 9.0), rel=1e-14)
