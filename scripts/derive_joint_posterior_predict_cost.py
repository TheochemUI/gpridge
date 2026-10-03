# SPDX-License-Identifier: MIT
"""Symbolic and numeric checks behind the per-evaluation cost of the joint
energy-gradient GP posterior and the one-Newton-step hyperparameter update
(gpr::posterior::JointPosterior, gpr::posterior::predictMean,
gpr::GaussianProcessRegression::newtonRefineHyperparameters).

Three claims the implementation rests on:

1. THE JOINT SE COVARIANCE BLOCK IS CLOSED-FORM AND RANK-STRUCTURED.
   For k(x, x') = sf2 exp(-1/2 sum_i (x_i - x'_i)^2 / l_i^2) on D = 3N
   Cartesian coordinates, with d_i = (x_i - x'_i) / l_i^2,

       dk/dx'_j        =  k d_j
       d2k/dx_i dx'_j  =  k (delta_ij / l_i^2 - d_i d_j).

   Every entry of the (1+D) x (1+D) joint block is k times an O(1)
   expression in d, so assembling the cross covariance of one query
   against n training rows costs n (1+D)^2 multiply-adds plus n
   exponentials. Nothing in the block requires a factorization, a solve,
   or a second pass over the training set.

2. THE POSTERIOR MEAN IS ONE MATVEC AGAINST A FIXED VECTOR. With
   alpha = K^-1 (y - m0) computed once per training revision, the joint
   mean at a query is m0(x) + k_*(x)^T alpha: cost n (1+D)^2 flops on top
   of claim 1. The prequential identity checked below,

       log N(y_{1:n+1}; 0, K_{n+1})
         = log N(y_{1:n}; 0, K_n) + log N(y_{n+1}; mu_{n+1|n}, v_{n+1|n}),

   is also why a new observation changes the evidence by ONE predictive
   term whose theta-gradient is O(1), while the Hessian of the n-row
   evidence grows like n.

3. ONE NEWTON STEP PER TRAINING REVISION KEEPS THE HYPERPARAMETERS AT
   THE OPTIMUM UP TO O(1/n^3). From claim 2 the optimum moves by
   |theta*_{n+1} - theta*_n| = O(1/n). Newton's method with an
   M-Lipschitz Hessian whose smallest eigenvalue is lambda ~ n contracts
   the error e -> (M / (2 lambda)) e^2, so one exact step started at the
   previous optimum lands within O(1/n^3) of the new one. A warm Newton
   step is therefore an exact-to-leading-order optimizer, with no
   cadence knob and no convergence loop, and its cost is one
   factorization plus O(p^2 m^2) for the Fisher block (p hyperparameters,
   m = n (1+D)).

Run: python scripts/derive_joint_posterior_predict_cost.py
"""

from __future__ import annotations

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import numpy as np
import sympy as sp


def check_joint_block_closed_form(dim: int = 4) -> None:
    sf2 = sp.symbols("sf2", positive=True)
    ls = sp.symbols(f"l1:{dim + 1}", positive=True)
    x = sp.symbols(f"x1:{dim + 1}", real=True)
    xp = sp.symbols(f"xp1:{dim + 1}", real=True)
    k = sf2 * sp.exp(
        -sp.Rational(1, 2) * sum(((x[i] - xp[i]) / ls[i]) ** 2 for i in range(dim))
    )
    d = [(x[i] - xp[i]) / ls[i] ** 2 for i in range(dim)]
    for j in range(dim):
        assert sp.simplify(sp.diff(k, xp[j]) - k * d[j]) == 0
        for i in range(dim):
            delta = 1 if i == j else 0
            closed = k * (delta / ls[i] ** 2 - d[i] * d[j])
            assert sp.simplify(sp.diff(k, x[i], xp[j]) - closed) == 0


def check_prequential_decomposition() -> None:
    # 2-point GP in 1-D, generic PSD kernel matrix entries.
    k11, k22, k12 = sp.symbols("k11 k22 k12", positive=True)
    y1, y2 = sp.symbols("y1 y2", real=True)
    K = sp.Matrix([[k11, k12], [k12, k22]])
    y = sp.Matrix([y1, y2])
    joint = (
        -sp.Rational(1, 2) * (y.T * K.inv() * y)[0]
        - sp.Rational(1, 2) * sp.log(K.det())
        - sp.log(2 * sp.pi)
    )
    mu = k12 / k11 * y1
    v = k22 - k12**2 / k11
    seq = (
        -sp.Rational(1, 2) * y1**2 / k11
        - sp.Rational(1, 2) * sp.log(k11)
        - sp.Rational(1, 2) * sp.log(2 * sp.pi)
        - sp.Rational(1, 2) * (y2 - mu) ** 2 / v
        - sp.Rational(1, 2) * sp.log(v)
        - sp.Rational(1, 2) * sp.log(2 * sp.pi)
    )
    assert sp.simplify(sp.expand_log(joint - seq, force=True)) == 0


def _nlml(theta: float, x: np.ndarray, y: np.ndarray, sn2: float = 1e-2) -> float:
    ell = np.exp(theta)
    K = np.exp(-0.5 * (x[:, None] - x[None, :]) ** 2 / ell**2) + sn2 * np.eye(x.size)
    L = np.linalg.cholesky(K)
    a = np.linalg.solve(L.T, np.linalg.solve(L, y))
    return 0.5 * y @ a + np.log(np.diag(L)).sum()


def _grad_hess(f, theta: float, h: float = 1e-4) -> tuple[float, float]:
    fp, fm, f0 = f(theta + h), f(theta - h), f(theta)
    return (fp - fm) / (2 * h), (fp - 2 * f0 + fm) / h**2


def _newton_to_convergence(f, theta: float) -> float:
    for _ in range(50):
        g, H = _grad_hess(f, theta)
        step = g / H
        theta -= step
        if abs(step) < 1e-10:
            break
    return theta


def check_one_newton_step_tracks_optimum() -> None:
    rng = np.random.default_rng(7)
    x_all = np.sort(rng.uniform(0.0, 20.0, 400))
    ell_true = 1.3
    K = np.exp(
        -0.5 * (x_all[:, None] - x_all[None, :]) ** 2 / ell_true**2
    ) + 1e-2 * np.eye(x_all.size)
    y_all = np.linalg.cholesky(K) @ rng.standard_normal(x_all.size)
    ratios = []
    for n in (50, 100, 200, 399):

        def f_n(t, n=n):
            return _nlml(t, x_all[:n], y_all[:n])

        def f_n1(t, n=n):
            return _nlml(t, x_all[: n + 1], y_all[: n + 1])

        theta_n = _newton_to_convergence(f_n, np.log(ell_true))
        theta_n1 = _newton_to_convergence(f_n1, theta_n)
        g, H = _grad_hess(f_n1, theta_n)
        one_step = theta_n - g / H
        e0, e1 = abs(theta_n - theta_n1), abs(one_step - theta_n1)
        assert e1 <= 0.05 * e0 + 1e-9, (n, e0, e1)
        ratios.append(e1 / max(e0**2, 1e-30))
    # Contraction constant M / (2 lambda) shrinks as the Hessian grows with n.
    assert ratios[-1] < ratios[0], ratios


if __name__ == "__main__":
    check_joint_block_closed_form()
    check_prequential_decomposition()
    check_one_newton_step_tracks_optimum()
    print("joint-posterior predict cost + one-step Newton: all checks pass")
