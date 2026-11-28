"""Environment types preserve chemistry, periodicity, and atom correspondence."""

import importlib
import importlib.util
from pathlib import Path
import unittest

from ase import Atoms
import numpy as np

MODULE = Path(__file__).parents[2] / "scripts" / "gp_environment_types.py"
spec = importlib.util.spec_from_file_location("gp_environment_types", MODULE)
env = importlib.util.module_from_spec(spec)
spec.loader.exec_module(env)


def require_descriptor(descriptor):
    if "soap" in descriptor and importlib.util.find_spec("featomic") is None:
        raise unittest.SkipTest("featomic is not installed")


class EnvironmentTypesTest(unittest.TestCase):
    def test_equivalent_hydrogens_share_a_type_and_oh_is_separate(self):
        frame = Atoms(
            "HHHO", positions=[[0, 0, 0], [0.74, 0, 0], [8.97, 0, 0], [8, 0, 0]]
        )
        for descriptor in ("knn", "soap", "knn+soap"):
            with self.subTest(descriptor=descriptor):
                require_descriptor(descriptor)
                types, _ = env.environment_types([frame], descriptor=descriptor)
                self.assertEqual(types[0], types[1])
                self.assertNotEqual(types[0], types[2])
                self.assertNotEqual(types[2], types[3])

    def test_symmetric_partner_exchange_is_distinct_from_spectator_h2(self):
        reactant = Atoms(
            "H6",
            positions=[
                [0, 0, 0],
                [0.74, 0, 0],
                [8, 0, 0],
                [8.74, 0, 0],
                [16, 0, 0],
                [16.74, 0, 0],
            ],
        )
        product = reactant.copy()
        product.positions[[0, 2]] = product.positions[[2, 0]]
        for descriptor in ("knn", "soap", "knn+soap"):
            with self.subTest(descriptor=descriptor):
                require_descriptor(descriptor)
                types, report = env.environment_types(
                    [reactant, product], descriptor=descriptor
                )
                self.assertEqual(report["reactive_atoms"], [0, 1, 2, 3])
                self.assertEqual(len(set(types[:4])), 1)
                self.assertEqual(types[4], types[5])
                self.assertNotEqual(types[0], types[4])

    def test_surface_features_preserve_periodic_images(self):
        surface = Atoms(
            "Cu4H",
            positions=[[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0], [0, 0, 1.5]],
            cell=[4, 4, 15],
            pbc=[True, True, False],
        )
        wrapped = surface.copy()
        wrapped.positions[0, 0] += 4
        for descriptor in ("knn", "soap", "knn+soap"):
            with self.subTest(descriptor=descriptor):
                require_descriptor(descriptor)
                features = env.describe_environments(
                    [surface, wrapped], descriptor=descriptor
                )
                np.testing.assert_allclose(features[0], features[1], atol=1e-12)

    def test_linear_molecule_is_rotation_and_permutation_invariant(self):
        frame = Atoms(
            "HCCH", positions=[[-1.66, 0, 0], [-0.60, 0, 0], [0.60, 0, 0], [1.66, 0, 0]]
        )
        rotated = frame.copy()
        rotated.rotate(63, "y")
        rotated.translate([3, -1, 8])
        order = [2, 3, 0, 1]
        for descriptor in ("knn", "soap", "knn+soap"):
            with self.subTest(descriptor=descriptor):
                require_descriptor(descriptor)
                values = env.describe_environments(
                    [frame, rotated], descriptor=descriptor
                )
                np.testing.assert_allclose(values[0], values[1], atol=1e-12)
                types, _ = env.environment_types([frame], descriptor=descriptor)
                reordered, _ = env.environment_types(
                    [frame[order]], descriptor=descriptor
                )
                original_partition = types[:, None] == types[None, :]
                reordered_partition = reordered[:, None] == reordered[None, :]
                np.testing.assert_array_equal(
                    original_partition[np.ix_(order, order)], reordered_partition
                )

    def test_clustering_does_not_chain_distinct_environments(self):
        distances = np.array([[0, 0.09, 0.18], [0.09, 0, 0.09], [0.18, 0.09, 0]])
        labels = env.complete_linkage_classes(distances, 0.1)
        self.assertEqual(len(set(labels)), 2)
        self.assertNotEqual(labels[0], labels[2])

    def test_rounding_error_in_distances_is_not_a_gap(self):
        noise = np.array(
            [[0, 1e-16, 2e-16], [1e-16, 0, 3e-16], [2e-16, 3e-16, 0]], dtype=float
        )
        self.assertEqual(env.largest_gap_threshold(noise), 3e-16)
        separated = np.array([[0, 1e-16, 0.5], [1e-16, 0, 0.5], [0.5, 0.5, 0]])
        self.assertEqual(env.largest_gap_threshold(separated), 1e-16)

    def test_zero_box_is_not_periodic(self):
        # A .con file stores a molecule with a zero box; a periodic read of
        # it must type the molecule as the same molecule without a cell.
        frame = Atoms(
            "CCHHHH",
            positions=[
                [0, 0, 0.67],
                [0, 0, -0.67],
                [0, 0.92, 1.23],
                [0, -0.92, 1.23],
                [0, 0.92, -1.23],
                [0, -0.92, -1.23],
            ],
        )
        boxed = frame.copy()
        boxed.pbc = True
        for descriptor in ("knn", "soap", "knn+soap"):
            with self.subTest(descriptor=descriptor):
                require_descriptor(descriptor)
                np.testing.assert_allclose(
                    env.describe_environments([boxed], descriptor=descriptor),
                    env.describe_environments([frame], descriptor=descriptor),
                    atol=1e-12,
                )
        _, report = env.environment_types([boxed])
        self.assertEqual(report["frames"][0]["pbc"], [False, False, False])

    def test_endpoint_correspondence_is_validated(self):
        frame = Atoms("OH", positions=[[0, 0, 0], [1, 0, 0]])
        with self.assertRaisesRegex(ValueError, "atom order"):
            env.environment_types([frame, frame[::-1]])

    def test_bond_types_join_conformers_and_split_neighbourhoods(self):
        # Ethanol with a staggered methyl: the three methyl hydrogens differ
        # in conformation, not in their bonds, and share a type; the
        # methylene and hydroxyl hydrogens have other bonded neighbourhoods.
        ethanol = Atoms(
            "CCOHHHHHH",
            positions=[
                [-1.168, -0.214, 0.000],
                [0.208, 0.399, 0.000],
                [1.164, -0.656, 0.000],
                [-1.931, 0.567, 0.000],
                [-1.302, -0.842, 0.884],
                [-1.302, -0.842, -0.884],
                [0.329, 1.031, 0.885],
                [0.329, 1.031, -0.885],
                [2.040, -0.257, 0.000],
            ],
        )
        types, report = env.environment_types([ethanol], descriptor="bonds")
        self.assertEqual(report["bond_hops"], 1)
        self.assertEqual(len({types[3], types[4], types[5]}), 1)
        self.assertEqual(types[6], types[7])
        # One hop: every C-bonded hydrogen reads H(C); the hydroxyl reads H(O).
        self.assertEqual(types[3], types[6])
        self.assertNotEqual(types[3], types[8])
        self.assertNotEqual(types[0], types[1])
        deeper, _ = env.environment_types([ethanol], descriptor="bonds", hops=2)
        self.assertEqual(len({deeper[3], deeper[4], deeper[5]}), 1)
        self.assertNotEqual(deeper[3], deeper[6])

    def test_bond_types_retain_reaction_roles_and_images(self):
        reactant = Atoms(
            "H6",
            positions=[
                [0, 0, 0],
                [0.74, 0, 0],
                [8, 0, 0],
                [8.74, 0, 0],
                [16, 0, 0],
                [16.74, 0, 0],
            ],
        )
        product = reactant.copy()
        product.positions[[0, 2]] = product.positions[[2, 0]]
        types, report = env.environment_types([reactant, product], descriptor="bonds")
        self.assertEqual(report["reactive_atoms"], [0, 1, 2, 3])
        self.assertEqual(types[4], types[5])
        self.assertNotEqual(types[0], types[4])
        surface = Atoms(
            "Cu4H",
            positions=[[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0], [0, 0, 1.5]],
            cell=[4, 4, 15],
            pbc=[True, True, False],
        )
        wrapped = surface.copy()
        wrapped.positions[0, 0] += 4
        features = env.describe_environments([surface, wrapped], descriptor="bonds")
        np.testing.assert_array_equal(features[0], features[1])

    def test_decaf_types_need_anneal_and_join_symmetric_atoms(self):
        # Staggered ethane, exactly symmetric: with few environments the
        # default radius is set by the spread within one class, so the six
        # hydrogens must be equivalent to rounding.
        hydrogens = [
            [1.018 * np.cos(angle), 1.018 * np.sin(angle), z]
            for offset, z in ((0.0, 1.164), (60.0, -1.164))
            for angle in np.radians(offset + 120.0 * np.arange(3))
        ]
        ethane = Atoms(
            "CCHHHHHH", positions=[[0, 0, 0.765], [0, 0, -0.765], *hydrogens]
        )
        anneal = importlib.util.find_spec("anneal")
        has_decaf = anneal is not None and hasattr(
            importlib.import_module("anneal"), "decaf_atom_classes"
        )
        if not has_decaf:
            with self.assertRaisesRegex(RuntimeError, "anneal"):
                env.environment_types([ethane], descriptor="decaf")
            raise unittest.SkipTest("anneal with decaf_atom_classes is not installed")
        types, report = env.environment_types([ethane], descriptor="decaf")
        self.assertEqual(report["cutoff_angstrom"], 3.5)
        self.assertGreater(report["decaf"]["radius"], 0)
        self.assertEqual(types[0], types[1])
        self.assertEqual(len(set(types[2:])), 1)
        self.assertNotEqual(types[0], types[2])
        boxed = ethane.copy()
        boxed.cell = [20, 20, 20]
        boxed.pbc = True
        boxed_types, _ = env.environment_types([boxed], descriptor="decaf")
        np.testing.assert_array_equal(boxed_types, types)
        periodic = ethane.copy()
        periodic.cell = [4, 4, 4]
        periodic.pbc = True
        with self.assertRaisesRegex(ValueError, "non-periodic"):
            env.environment_types([periodic], descriptor="decaf")

    def test_radial_features_preserve_bond_length_information(self):
        frame = Atoms("H4", positions=[[0, 0, 0], [0.74, 0, 0], [8, 0, 0], [9.4, 0, 0]])
        for descriptor in ("knn", "knn+soap"):
            with self.subTest(descriptor=descriptor):
                require_descriptor(descriptor)
                types, _ = env.environment_types([frame], descriptor=descriptor)
                self.assertEqual(types[0], types[1])
                self.assertEqual(types[2], types[3])
                self.assertNotEqual(types[0], types[2])


if __name__ == "__main__":
    unittest.main()
