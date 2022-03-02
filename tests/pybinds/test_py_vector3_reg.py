from pyegpr import vector3_reg as v3reg
import numpy as np


def test_repr():
    a = v3reg()
    assert str(a) == "0 0 0"


def test_default_constructor():
    a = v3reg()
    assert str(a) == "0 0 0"
    b = v3reg(1, 2, 3)
    assert str(b) == "1 2 3"
    c = b.__copy__()
    assert str(c) == str(b)


def test_operators():
    a = v3reg(1, 1, 18)
    b = v3reg(1, 2, 3)
    assert str(a + b) == "2 3 21"
    assert str(a - b) == "0 -1 15"
    assert str(a * b) == "1 2 54"
    assert str(a / b) == "1 0.5 6"
    assert str(a / b) == "1 0.5 6"
    a += b
    assert (a) == "2 3 21"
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
    assert str(a) == "1 2 2.3"


def test_cross():
    a = v3reg(1, 2, 3)
    b = v3reg(4, 5, 6)
    assert a.cross(b) == "-3 6 -3"
