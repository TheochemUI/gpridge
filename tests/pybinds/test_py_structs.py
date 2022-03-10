import pyegpr as egpr
import numpy as np


def test_assign_many():
    a = egpr.AtomsPositionAndType()
    a.positions = np.array([1, 2, 3, 4, 5, 6]).reshape(2, 3)
    assert a.positions.shape == (2, 3)
    np.testing.assert_array_equal(a.positions[0], np.array([1, 2, 3]))
    np.testing.assert_array_equal(a.positions[1], np.array([4, 5, 6]))

def test_assign_one():
    a = egpr.AtomsPositionAndType()
    a.positions = np.array([1, 2, 3])
    assert a.positions.shape == (1, 3)
    np.testing.assert_array_equal(a.positions, np.array([1., 2., 3.]).reshape(1,3))
    np.testing.assert_array_equal(a.positions.squeeze(), np.array([1, 2, 3]))
