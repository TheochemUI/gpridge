"""An additive covariance family includes its individual components exactly."""

import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "bench" / "terra"))
from compare_species_kernels import fit_components, leave_one_out_scores


class SpeciesKernelFitTest(unittest.TestCase):
    def test_block_loo_matches_explicit_geometry_removal(self):
        rng = np.random.default_rng(831)
        features = rng.normal(size=(9, 5))
        covariance = features @ features.T + 0.1 * np.eye(9)
        targets = rng.normal(size=9)
        expected_nll = 0.0
        residuals = []
        for held in np.arange(9).reshape(3, 3):
            kept = np.setdiff1d(np.arange(9), held)
            observed = covariance[np.ix_(kept, kept)]
            cross = covariance[np.ix_(held, kept)]
            residual = targets[held] - cross @ np.linalg.solve(observed, targets[kept])
            conditional = covariance[np.ix_(held, held)] - cross @ np.linalg.solve(
                observed, cross.T
            )
            sign, logdet = np.linalg.slogdet(conditional)
            self.assertEqual(sign, 1.0)
            expected_nll += 0.5 * (
                3 * np.log(2 * np.pi)
                + logdet
                + residual @ np.linalg.solve(conditional, residual)
            )
            residuals.append(residual)
        actual = leave_one_out_scores(covariance, targets, 3)
        self.assertAlmostEqual(actual["block_loo_nlpd"], expected_nll, places=10)
        residuals = np.asarray(residuals)
        self.assertAlmostEqual(
            actual["block_loo_energy_rmse_eV"],
            np.sqrt(np.mean(residuals[:, 0] ** 2)),
            places=12,
        )
        self.assertAlmostEqual(
            actual["block_loo_force_rmse_eV_per_A"],
            np.sqrt(np.mean(residuals[:, 1:] ** 2)),
            places=12,
        )

    def test_combined_fit_can_remove_an_unhelpful_component(self):
        smooth = np.eye(6)
        stiff = np.diag([1.0, 1e14, 1.0, 1e14, 1.0, 1e14])
        targets = np.array([[-1.0, 1.0], [0.0, 0.5], [1.0, -0.5]])
        train, test = np.array([0, 1]), np.array([2])
        single = fit_components([smooth], targets, train, test, 2, 2e-4)
        combined = fit_components([smooth, stiff], targets, train, test, 2, 2e-4)
        self.assertLessEqual(combined["nlml"], single["nlml"] + 1e-8)
        self.assertEqual(combined["signal_variances"][1], 0.0)


if __name__ == "__main__":
    unittest.main()
