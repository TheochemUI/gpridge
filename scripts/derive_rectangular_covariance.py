if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json
import sympy as s

a, c, f = s.symbols("a c f", positive=True)
b, d, e = s.symbols("b d e", real=True)
L = s.Matrix([[a, 0, 0], [b, c, 0], [d, e, f]])
A = s.Matrix(3, 2, s.symbols("a0:6"))
B = s.Matrix(3, 1, s.symbols("b0:3"))
W = L.inv()
P = W.T * W
whitened = (W * A).T * (W * B)
right = A.T * (P * B)
left = (P * A).T * B
for name, value in [("right", right), ("left", left)]:
    difference = (whitened - value).applyfunc(s.simplify)
    assert difference == s.zeros(2, 1), (name, difference)
    print(json.dumps({"identity": name, "verified": True}))
