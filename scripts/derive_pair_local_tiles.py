# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13,<2"]
# ///
"""Symbolic derivation of the pair-local joint covariance tile.

The Sexpat kernel on inverse pair distances is

    K(x, x') = m exp(-S),   S = sum_f w_f (q_f(x) - q_f(x'))^2,

with q_f = 1 / r_f and w_f = 1 / l_{t(f)}^2. The joint [energy; gradient]
covariance between configurations x and x' is the (1 + D) x (1 + D) tile

    K [ 1      h^T            ]
      [ -g     -g h^T + 2 S_J ],   g = 2 sum_f w_f d_f J_f(x),
                                   h = 2 sum_f w_f d_f J_f(x'),
                                   S_J = sum_f w_f J_f(x) J_f(x')^T,

where d_f = q_f(x) - q_f(x') and J_f is the Cartesian gradient of q_f.
gpr/ml/gp/PairLocalKernel.cpp evaluates this tile and its derivative with
respect to each log length; this script derives both from the kernel by
differentiation and checks every entry against the closed forms the code
uses, including the diagonal tile x = x' and the derivative

    d tile / d log l_t = 2 S_t tile + K [ 0, -2 h_t^T ; 2 g_t, 2 g_t h^T + 2 g h_t^T - 4 S_{J,t} ],

with S_t = sum_{f in t} w_f d_f^2 and g_t, h_t, S_{J,t} the type-t parts.
The model here has two moving atoms in one dimension and two pair types
(the atom pair and a pair with a frozen atom), which exercises the sparse
structure of J_f without loss of generality in the algebra.
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main() -> None:
    # Two moving atoms on a line (D = 2), one frozen atom at c, with the
    # ordering x1 < x2, c < x2 fixed so that every distance is a difference.
    x1, x2, y1, y2, c = sp.symbols("x1 x2 y1 y2 c", real=True)
    m, l1, l2 = sp.symbols("m l1 l2", positive=True)
    X = sp.Matrix([x1, x2])
    Y = sp.Matrix([y1, y2])

    def q(pos):
        return sp.Matrix([1 / (pos[1] - pos[0]), 1 / (pos[1] - c)])

    types = [0, 1]
    lengths = [l1, l2]
    w = [1 / lengths[t] ** 2 for t in types]

    qX, qY = q(X), q(Y)
    S = sum(w[f] * (qX[f] - qY[f]) ** 2 for f in range(2))
    K = m * sp.exp(-S)

    # Every entry of the tile and of its derivatives is K times a rational
    # function of the coordinates; the checks divide by K and cancel.
    def ratio_zero(expr):
        e = sp.cancel(sp.expand(expr / K))
        assert e == 0, e

    tile = sp.zeros(3, 3)
    tile[0, 0] = K
    for a in range(2):
        tile[0, 1 + a] = sp.diff(K, Y[a])
        tile[1 + a, 0] = sp.diff(K, X[a])
        for b in range(2):
            tile[1 + a, 1 + b] = sp.diff(K, X[a], Y[b])

    JX = qX.jacobian(X)
    JY = qY.jacobian(Y)
    d = qX - qY
    g = sp.Matrix([2 * sum(w[f] * d[f] * JX[f, a] for f in range(2)) for a in range(2)])
    h = sp.Matrix([2 * sum(w[f] * d[f] * JY[f, a] for f in range(2)) for a in range(2)])
    SJ = sum((w[f] * JX[f, :].T * JY[f, :] for f in range(2)), sp.zeros(2, 2))
    closed = sp.zeros(3, 3)
    closed[0, 0] = K
    closed[0, 1:] = K * h.T
    closed[1:, 0] = -K * g
    closed[1:, 1:] = K * (-g * h.T + 2 * SJ)
    for i in range(3):
        for j in range(3):
            ratio_zero(tile[i, j] - closed[i, j])

    # Diagonal tile x = x': d = 0, so g = h = 0 and the tile is K [1, 0; 0, 2 S_J].
    same = {y1: x1, y2: x2}
    diag = closed.subs(same)
    assert sp.simplify(diag[0, 0] - m) == 0
    assert diag[0, 1:] == sp.zeros(1, 2)
    assert diag[1:, 0] == sp.zeros(2, 1)
    SJ_diag = SJ.subs(same)
    for i in range(2):
        for j in range(2):
            assert sp.cancel(sp.expand(diag[1 + i, 1 + j] - 2 * m * SJ_diag[i, j])) == 0

    # Derivative with respect to each log length: theta = log l_t.
    for t in range(2):
        theta = sp.symbols(f"theta{t}", real=True)
        derivative = sp.diff(tile.subs(lengths[t], sp.exp(theta)), theta).subs(
            theta, sp.log(lengths[t])
        )
        S_t = sum(w[f] * d[f] ** 2 for f in range(2) if types[f] == t)
        g_t = sp.Matrix(
            [
                2 * sum(w[f] * d[f] * JX[f, a] for f in range(2) if types[f] == t)
                for a in range(2)
            ]
        )
        h_t = sp.Matrix(
            [
                2 * sum(w[f] * d[f] * JY[f, a] for f in range(2) if types[f] == t)
                for a in range(2)
            ]
        )
        SJ_t = sum(
            (w[f] * JX[f, :].T * JY[f, :] for f in range(2) if types[f] == t),
            sp.zeros(2, 2),
        )
        closed_t = 2 * S_t * closed
        closed_t[0, 1:] += K * (-2 * h_t.T)
        closed_t[1:, 0] += K * (2 * g_t)
        closed_t[1:, 1:] += K * (2 * g_t * h.T + 2 * g * h_t.T - 4 * SJ_t)
        for i in range(3):
            for j in range(3):
                ratio_zero(derivative[i, j] - closed_t[i, j])

    # Derivative with respect to log m is the tile itself.
    theta_m = sp.symbols("theta_m", real=True)
    dm = sp.diff(tile.subs(m, sp.exp(theta_m)), theta_m).subs(theta_m, sp.log(m))
    for i in range(3):
        for j in range(3):
            ratio_zero(dm[i, j] - tile[i, j])
    print("pair-local tile and its log-length derivatives verified")


if __name__ == "__main__":
    main()
