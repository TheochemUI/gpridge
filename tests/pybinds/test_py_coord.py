from pyegpr import coord
import utils as ut
import numpy as np


def test_repr():
    a = coord()
    a.resize(3, 3, True)
    a.assignFromEigenMatrix(np.array([1, 2, 3, 4, 5, 6, 7, 8, 9]).reshape(3, 3))
    assert str(a) == "<Coord object>"


def test_eigenreductions():
    a = coord()
    avec = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9],
                    dtype=np.dtype('float64'))
    a.resize(3, 3, True)
    a.assignFromEigenMatrix(avec.reshape(3, 3))
    np.testing.assert_array_equal(avec.reshape(3, 3), a.extractEigenMatrix())
    np.testing.assert_array_equal(a.extractEigenVector(), avec)
    np.testing.assert_array_equal(a.extractRowAsEigenVector(0), avec[0:3])
    np.testing.assert_array_equal(a.extractRowAsEigenVector(1), avec[3:6])
    np.testing.assert_array_equal(a.extractRowAsEigenVector(2), avec[6:9])
    acolred = np.array([1, 2, 4, 5, 7, 8],
                       dtype=np.dtype('float64'))
    a.deleteColumn(2)
    np.testing.assert_array_equal(a.extractEigenMatrix(),
                                  acolred.reshape(3, 2))
    a.deleteRow(2)
    np.testing.assert_array_equal(a.extractEigenMatrix(),
                                  acolred[0:-2].reshape(2, 2))


def test_listreductions():
    a = coord()
    avec = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9],
                    dtype=np.dtype('float64'))
    a.resize(3, 3, True)
    a.assignFromEigenMatrix(avec.reshape(3, 3))
    assert a.getInternalVector() == avec.tolist()
    assert a.extractRowAsVector(0) == avec.tolist()[0:3]
    assert a.extractRowAsVector(1) == avec.tolist()[3:6]
    assert a.extractRowAsVector(2) == avec.tolist()[6:9]


def test_operations():
    a = coord()
    avec = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9],
                    dtype=np.dtype('float64'))
    a.resize(3, 3, True)
    a.assignFromEigenMatrix(avec.reshape(3, 3))
    assert a.npoints == 3
    assert a.dimensions == 2
    assert a.getMean() == np.mean(avec)
    assert a.getMaxAbsEltInRow(1) == np.max(avec[3:6])
    assert a.getMaxAbsElt() == np.max(avec)
    assert a.getMinElt() == np.min(avec)
