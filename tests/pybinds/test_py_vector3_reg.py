from pyegpr import vector3_reg as v3reg
import utils as ut
import numpy as np


def test_repr():
    a = v3reg()
    assert str(a) == "0 0 0"


def test_members():
    a = v3reg(1, 2, 3)
    assert a.x == 1
    assert a.y == 2
    assert a.z == 3
    np.testing.assert_array_equal(a.data,
                                  np.array([1, 2, 3]))


def test_default_constructor():
    a = v3reg()
    assert ut.npv3_eqv(v3r=a,
                       npv=np.array([0, 0, 0]))
    assert ut.npv3_eqv(v3r=v3reg(1, 2, 3),
                       npv=np.array([1, 2, 3]))
    c = a.__copy__()
    assert str(c) == str(a)


def test_operators():
    a = v3reg(1, 1, 18)
    a_np = np.array([1, 1, 18])
    b = v3reg(1, 2, 3)
    b_np = np.array([1, 2, 3])
    assert ut.npv3_eqv(v3r=a + b,
                       npv=a_np + b_np)
    assert ut.npv3_eqv(v3r=a - b,
                       npv=a_np - b_np)
    assert ut.npv3_eqv(v3r=a * b,
                       npv=a_np * b_np)
    assert ut.npv3_eqv(v3r=a / b,
                       npv=a_np / b_np)
    a += b
    assert str(a) == "2 3 21"
    a -= b
    assert str(a) == "1 1 18"
    a += 1
    assert str(a) == "2 2 19"
    a -= 1
    assert str(a) == "1 1 18"
    a *= 2
    assert str(a) == "2 2 36"
    a /= 2
    assert str(a) == "1 1 18"


def test_set():
    a = v3reg()
    a.set(x=1, y=2, z=2.3)
    assert ut.npv3_eqv(v3r=a,
                       npv=np.array([1, 2, 2.3]))


def test_cross():
    a = v3reg(1, 2, 3)
    b = v3reg(4, 5, 6)
    a_np = np.array([1, 2, 3])
    b_np = np.array([4, 5, 6])
    assert str(a.cross(b)) == "-3 6 -3"
    assert ut.npv3_eqv(v3r=a.cross(b),
                       npv=np.cross(a_np, b_np))


def test_dot():
    a = v3reg(1, 2, 3)
    b = v3reg(4, 5, 6)
    a_np = np.array([1, 2, 3])
    b_np = np.array([4, 5, 6])
    assert str(a.dot(b)) == "32.0"
    assert ut.npv3_eqv(v3r=a.dot(b),
                       npv=np.dot(a_np, b_np))


def test_length_rlength():
    a = v3reg(1, 2, 3)
    a_np = np.array([1, 2, 3])
    a_dist = np.sqrt(np.sum(a_np**2))
    assert ut.npv3_eqv(v3r=a.length(),
                       npv=a_dist)
    assert ut.npv3_eqv(v3r=a.rlength(),
                       npv=1/a_dist)


def test_normalize():
    a = v3reg(1, 2, 3)
    a_np = np.array([1, 2, 3])
    a_normalized = a_np / np.sqrt(np.sum(a_np**2))
    assert ut.npv3_eqv(v3r=a.normalize(),
                       npv=a_normalized)


def test_pack():
    a = v3reg(1, 2, 3)
    a_np = np.array([1, 2, 3])
    assert ut.npv3_eqv(v3r=a.pack(),
                       npv=np.sum(a_np))
