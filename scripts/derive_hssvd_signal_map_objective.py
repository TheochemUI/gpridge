#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy>=1.12"]
# ///
"""Derive the noisy signal-kernel HS-SVD MAP objective identities.

The MAP/NLML objective uses a signal kernel

    K = Q diag(s_i^2) Q.T

with orthonormal Q and Gaussian observation noise sigma^2 I.  This script
checks the inverse, log determinant, and trace term used by the HS-SVD
objective-gradient path:

    C^{-1} = sigma^{-2} (I - Q rho Q.T),
    rho_i = s_i^2 / (s_i^2 + sigma^2),
    log det(C) = sum_i log(s_i^2 + sigma^2) + (n-r) log(sigma^2),
    d NLML/d theta = 1/2 tr((C^{-1} - alpha alpha.T) dC) + d prior.

The C++ gradient code stores the positive trace primitive C^{-1}; its
covariance-gradient accumulator combines trace and quadratic terms with the
same sign convention as the Cholesky reference.
"""

from __future__ import annotations

import sympy as sp


def main() -> None:
    s1, s2, sigma2 = sp.symbols("s1 s2 sigma2", positive=True)
    d11, d12, d22 = sp.symbols("d11 d12 d22")
    y1, y2, y3 = sp.symbols("y1 y2 y3")

    S2 = sp.diag(s1**2, s2**2)
    Q = sp.Matrix([[1, 0], [0, 1], [0, 0]])
    I = sp.eye(3)
    C = Q * S2 * Q.T + sigma2 * I
    Cinv = C.inv()

    rho = sp.diag(s1**2 / (s1**2 + sigma2), s2**2 / (s2**2 + sigma2))
    hssvd_inv = sigma2**-1 * (I - Q * rho * Q.T)
    assert sp.simplify(Cinv - hssvd_inv) == sp.zeros(3)

    logdet_diag = sp.log(C.det())
    logdet_hssvd = sp.log(s1**2 + sigma2) + sp.log(s2**2 + sigma2) + sp.log(
        sigma2
    )
    assert sp.simplify(logdet_diag - logdet_hssvd) == 0

    dK = sp.Matrix([[d11, d12, 0], [d12, d22, 0], [0, 0, 0]])
    y = sp.Matrix([y1, y2, y3])
    alpha = Cinv * y
    nlml = sp.Rational(1, 2) * (logdet_diag + (y.T * Cinv * y)[0])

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
