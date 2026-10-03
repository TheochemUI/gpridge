"""Check the bordered inverse diagonal against an independent dense inverse."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json
import sympy as s

a, c, d, f = s.symbols("a c d f", positive=True)
b, e, v0, v1, v2, v3 = s.symbols("b e v0 v1 v2 v3", real=True)
old = s.Matrix([[a, 0], [b, c]])
schur = s.Matrix([[d, 0], [e, f]])
border = s.Matrix([[v0, v1], [v2, v3]])
lower = old.row_join(s.zeros(2)).col_join(border.row_join(schur))
inverse = lower.inv()
precision = inverse.T * inverse
columns = precision[:, 2:]
correction = columns[:2, :] * schur
old_precision = old.inv().T * old.inv()
for row in range(2):
    updated = old_precision[row, row] + sum(x * x for x in correction[row, :])
    assert s.simplify(updated - precision[row, row]) == 0
assert (inverse[2:, 2:] * schur - s.eye(2)).applyfunc(s.simplify) == s.zeros(2)
assert (columns[2:, :] - schur.inv().T * schur.inv()).applyfunc(s.simplify) == s.zeros(
    2
)
print(
    json.dumps({"old_diagonal_updates": 2, "schur_solve": True, "new_diagonal": True})
)
