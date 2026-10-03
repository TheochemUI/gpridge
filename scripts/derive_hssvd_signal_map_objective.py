#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy>=1.12"]
# ///
"""Derive the noisy signal-kernel HS-SVD MAP objective identities.

The MAP/NLML objective uses a signal kernel

    K = Q diag(lambda_i) Q.T

with orthonormal Q and Gaussian observation noise sigma^2 I.  The signal
eigenvalues may be signed by roundoff; the objective path requires only the
noisy eigenvalues c_i = lambda_i + sigma^2 to be positive. This script checks
the inverse, log determinant, and trace term used by the HS-SVD
objective-gradient path:

    C^{-1} = sigma^{-2} (I - Q rho Q.T),
    C^{-1} = Q diag((lambda_i + sigma^2)^-1) Q.T
             + sigma^{-2} (I - Q Q.T),
    rho_i = lambda_i / (lambda_i + sigma^2),
    log det(C) = sum_i log(lambda_i + sigma^2) + (n-r) log(sigma^2),
    d NLML/d theta = 1/2 tr((C^{-1} - alpha alpha.T) dC) + d prior.

The C++ gradient code stores the positive trace primitive C^{-1}; its
covariance-gradient accumulator combines trace and quadratic terms with the
same sign convention as the Cholesky reference.
"""

from __future__ import annotations

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main() -> None:
    lam1, lam2 = sp.symbols("lambda1 lambda2", real=True)
    sigma2 = sp.symbols("sigma2", positive=True)
    d11, d12, d22 = sp.symbols("d11 d12 d22")
    y1, y2, y3 = sp.symbols("y1 y2 y3")

    Lambda = sp.diag(lam1, lam2)
    Q = sp.Matrix([[1, 0], [0, 1], [0, 0]])
    eye = sp.eye(3)
    C = Q * Lambda * Q.T + sigma2 * eye
    Cinv = C.inv()

    rho = sp.diag(lam1 / (lam1 + sigma2), lam2 / (lam2 + sigma2))
    hssvd_inv = sigma2**-1 * (eye - Q * rho * Q.T)
    assert sp.simplify(Cinv - hssvd_inv) == sp.zeros(3)

    logdet_det = C.det()
    logdet_product = sigma2 * (lam1 + sigma2) * (lam2 + sigma2)
    assert sp.factor(logdet_det - logdet_product) == 0
    logdet_hssvd = sp.log(lam1 + sigma2) + sp.log(lam2 + sigma2) + sp.log(sigma2)

    dK = sp.Matrix([[d11, d12, 0], [d12, d22, 0], [0, 0, 0]])
    y = sp.Matrix([y1, y2, y3])
    alpha = Cinv * y
    nlml = sp.Rational(1, 2) * (logdet_hssvd + (y.T * Cinv * y)[0])

    # Directional derivative with respect to a symbolic signal perturbation dK.
    t = sp.symbols("t")
    Ct = C + t * dK
    directional = sp.diff(
        sp.Rational(1, 2) * (sp.log(Ct.det()) + (y.T * Ct.inv() * y)[0]), t
    ).subs(t, 0)
    trace_form = sp.Rational(1, 2) * sp.trace((Cinv - alpha * alpha.T) * dK)
    assert sp.simplify(directional - trace_form) == 0
    noise_trace_form = sp.Rational(1, 2) * sp.trace(
        (Cinv - alpha * alpha.T) * sp.eye(3)
    )
    assert sp.factor(sp.together(sp.diff(nlml, sigma2) - noise_trace_form)) == 0

    print("HS-SVD signal MAP objective identities verified")


if __name__ == "__main__":
    main()
