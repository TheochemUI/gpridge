from pyegpr import vector3_reg as v3reg

def test_repr():
    a = v3reg()
    assert str(a) == "0 0 0"
