"""An additive covariance family includes its individual components exactly."""

import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "bench" / "terra"))
from compare_species_kernels import fit_components


class SpeciesKernelFitTest(unittest.TestCase):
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
