"""A species-resolved energy kernel differentiates Cartesian observations."""

import importlib.util
import sys
from pathlib import Path
import unittest

from ase import Atoms
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
from gp_species_kernel import (
    pair_kernel_block,
    soap_with_jacobians,
    species_kernel_block,
)


class SpeciesKernelTest(unittest.TestCase):
    def test_pair_kernel_uses_native_sexpat_length_units(self):
        result = pair_kernel_block(
            np.array([1.0]),
            np.ones((1, 1)),
            np.array([0.0]),
            np.ones((1, 1)),
            np.ones(1),
        )
        expected = np.exp(-1.0) * np.array([[1.0, 2.0], [-2.0, -2.0]])
        np.testing.assert_allclose(result, expected, rtol=1e-14, atol=1e-14)

    def test_equal_descriptors_of_different_elements_have_zero_covariance(self):
        values = np.array([[0.6, 0.8]])
        jacobian = np.zeros((1, 3, 2))
        same = species_kernel_block(values, jacobian, [1], values, jacobian, [1])
        different = species_kernel_block(values, jacobian, [1], values, jacobian, [6])
        self.assertAlmostEqual(same[0, 0], 1.0)
        np.testing.assert_array_equal(different, np.zeros((4, 4)))

    def test_cartesian_force_covariance_is_the_energy_derivative(self):
        if importlib.util.find_spec("featomic") is None:
            self.skipTest("featomic is not installed")
        a = Atoms("OHH", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
        b = a.copy()
        b.positions[1] += [0.04, 0.03, 0.01]
        step = 1e-5
        plus, minus = b.copy(), b.copy()
        plus.positions[1, 0] += step
        minus.positions[1, 0] -= step
        values, jac = soap_with_jacobians([a, b, plus, minus])
        center = species_kernel_block(
            values[0], jac[0], a.numbers, values[1], jac[1], b.numbers
        )
        kp = species_kernel_block(
            values[0], jac[0], a.numbers, values[2], jac[2], b.numbers
        )
        km = species_kernel_block(
            values[0], jac[0], a.numbers, values[3], jac[3], b.numbers
        )
        np.testing.assert_allclose(
            center[:, 4], (kp[:, 0] - km[:, 0]) / (2 * step), rtol=2e-5, atol=2e-6
        )

    def test_joint_energy_gradient_covariance_is_positive_semidefinite(self):
        if importlib.util.find_spec("featomic") is None:
            self.skipTest("featomic is not installed")
        a = Atoms("HCN", positions=[[0, 0, 0], [1.06, 0, 0], [2.22, 0, 0]])
        b = a.copy()
        b.positions[0, 1] += 0.15
        values, jac = soap_with_jacobians([a, b])
        blocks = [
            [
                species_kernel_block(
                    values[i], jac[i], a.numbers, values[j], jac[j], a.numbers
                )
                for j in range(2)
            ]
            for i in range(2)
        ]
        kernel = np.block(blocks)
        np.testing.assert_allclose(kernel, kernel.T, atol=1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(kernel).min(), -1e-10)
        for i in range(2):
            for axis in range(3):
                np.testing.assert_allclose(
                    blocks[i][i][1 + axis :: 3].sum(axis=0), 0, atol=1e-10
                )


if __name__ == "__main__":
    unittest.main()
