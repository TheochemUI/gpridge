#!/usr/bin/env python3
"""SymPy and mpmath derivation of the closed forms in gpr/bo/KernelEmbedding.cpp.

Each CHECK line is an identity used by the derivative kernel embeddings:

  * kernel jets psi, psi', psi'' of the unit-variance SE, Matern-3/2 and
    Matern-5/2 factors, and the product-kernel covariance of two directional
    derivative functionals;
  * the derivative of the box kernel mean, d/dx int_a^b psi(|s-x|) ds =
    psi(a-x) - psi(b-x);
  * the SE Gaussian kernel mean and its derivative in x;
  * the half-line moment recurrence, the erfcx representation and the
    continued fraction used for the Matern Gaussian mean, compared with
    quadrature at 50 digits;
  * the gamma scale mixture identity behind gpr::bo::maternMixtureRule.

Symbolic identities are exact (simplify to zero). Numeric identities use
mpmath at 50 digits. Quadrature-only comparisons require relative agreement of
1e-30; comparisons that go through numerical differentiation (mp.diff, step of
order 10^-25) or through the cancelling forward recurrence require 1e-20. Both
are far below the double precision the C++ evaluates in. The continued fraction
is truncated at 4000 terms and compared at 1e-12 for z > 0; the C++ uses it only
for z >= 2 sqrt(2), where 0.5 (log(eps)/4)^2 terms reach machine precision.
"""

if not __debug__:
    raise RuntimeError("mathematical verification requires assertions; omit -O")

import sys

import mpmath as mp
import sympy as sp

mp.mp.dps = 50
TOLERANCE = mp.mpf("1e-30")

ell = sp.symbols("ell", positive=True)
d = sp.symbols("d", positive=True)


def check(name, ok):
    print(f"CHECK {name} {bool(ok)}")
    if not ok:
        raise SystemExit(f"{name} failed")


def zero(expression):
    return sp.simplify(expression) == 0


def jets():
    """Return {name: (psi, psi', psi'')} in code form, for d > 0."""
    a3 = sp.sqrt(3) * d / ell
    a5 = sp.sqrt(5) * d / ell
    u = d / ell
    return {
        "SE": (
            sp.exp(-u**2 / 2),
            -(u / ell) * sp.exp(-u**2 / 2),
            (u**2 - 1) / ell**2 * sp.exp(-u**2 / 2),
        ),
        "M32": (
            (1 + a3) * sp.exp(-a3),
            -3 * d / ell**2 * sp.exp(-a3),
            3 / ell**2 * (a3 - 1) * sp.exp(-a3),
        ),
        "M52": (
            (1 + a5 + a5**2 / 3) * sp.exp(-a5),
            -sp.Rational(5, 3) / ell**2 * d * (1 + a5) * sp.exp(-a5),
            sp.Rational(5, 3) / ell**2 * (a5**2 - a5 - 1) * sp.exp(-a5),
        ),
    }


def check_jets():
    for name, (psi, first, second) in jets().items():
        check(f"jet_first_{name}", zero(sp.diff(psi, d) - first))
        check(f"jet_second_{name}", zero(sp.diff(psi, d, 2) - second))
    # Matern-3/2 is C^2 at the origin: psi''(0+) = -3/ell^2 equals the second
    # derivative of its Taylor series 1 - a^2/2 + a^3/3 - ... in signed d.
    _, _, second32 = jets()["M32"]
    check("m32_second_at_origin", sp.limit(second32, d, 0, "+") == -3 / ell**2)
    _, _, second52 = jets()["M52"]
    check("m52_second_at_origin", sp.limit(second52, d, 0, "+") == -sp.Rational(5, 3) / ell**2)


def check_product_covariance():
    """cov(d_i f(x), d_j f(y)) for k(x-y) = prod_l psi_l(x_l - y_l)."""
    x1, x2, y1, y2 = sp.symbols("x1 x2 y1 y2", real=True)
    l1, l2 = sp.symbols("l1 l2", positive=True)
    psi = lambda z, l: sp.exp(-z**2 / (2 * l**2))
    psi1 = lambda z, l: -z / l**2 * sp.exp(-z**2 / (2 * l**2))
    psi2 = lambda z, l: (z**2 - l**2) / l**4 * sp.exp(-z**2 / (2 * l**2))
    kernel = psi(x1 - y1, l1) * psi(x2 - y2, l2)
    d1, d2 = x1 - y1, x2 - y2
    check("directional_cov_11", zero(sp.diff(kernel, x1, y1) + psi2(d1, l1) * psi(d2, l2)))
    check("directional_cov_22", zero(sp.diff(kernel, x2, y2) + psi2(d2, l2) * psi(d1, l1)))
    check(
        "directional_cov_12",
        zero(sp.diff(kernel, x1, y2) + psi1(d1, l1) * psi1(d2, l2)),
    )
    # d_x d_y k = -psi'' for the diagonal term, which is the signed form the
    # C++ stores: cov(d f(x), d f(y)) = -psi''(x - y).
    check("directional_cov_sign", zero(sp.diff(psi(x1 - y1, l1), x1, y1) + psi2(x1 - y1, l1)))


def check_box_mean_derivative():
    x, a, b, s, t = sp.symbols("x a b s t", real=True)
    # Explicit antiderivatives for the Matern factors.
    for name in ("M32", "M52"):
        psi_d = jets()[name][0]
        mean_explicit = sp.integrate(psi_d.subs(d, x - s), (s, a, x)) + sp.integrate(
            psi_d.subs(d, s - x), (s, x, b)
        )
        value = psi_d.subs(d, x - a) - psi_d.subs(d, b - x)
        check(
            f"box_mean_derivative_{name}",
            zero(sp.diff(mean_explicit, x) - value),
        )
    # SE: the mean is erf-based, so verify through the same Leibniz rule
    # numerically at 50 digits.
    se = lambda z: mp.e ** (-(z**2) / 2)
    for ell_v, xv, av, bv in [(0.7, 0.3, -0.5, 1.2), (1.9, -0.2, -1.0, 0.4)]:
        ell_v, xv, av, bv = map(mp.mpf, (ell_v, xv, av, bv))
        psi_e = lambda z: se(z / ell_v)
        mean_fn = lambda xx: mp.quad(lambda ss: psi_e(ss - xx), [av, bv])
        slope = mp.diff(mean_fn, xv)
        closed = psi_e(av - xv) - psi_e(bv - xv)
        check("box_mean_derivative_SE", abs(slope - closed) < mp.mpf("1e-20"))


def check_se_gaussian_mean():
    u, x, m = sp.symbols("u x m", real=True)
    s2 = sp.symbols("s2", positive=True)
    total = ell**2 + s2
    closed = ell / sp.sqrt(total) * sp.exp(-(x - m) ** 2 / (2 * total))
    # Completing the square: the exponent splits into a Gaussian in u with
    # variance sigma2 and mean mu, times exp(-(x-m)^2 / (2 total)).
    sigma2 = ell**2 * s2 / total
    mu = (s2 * x + ell**2 * m) / total
    exponent = -((u - x) ** 2) / (2 * ell**2) - (u - m) ** 2 / (2 * s2)
    split = -((u - mu) ** 2) / (2 * sigma2) - (x - m) ** 2 / (2 * total)
    check("se_gaussian_complete_square", zero(exponent - split))
    # The remaining Gaussian integral is sqrt(2 pi sigma2); dividing by the
    # normaliser sqrt(2 pi s2) of the measure leaves sqrt(sigma2 / s2).
    check(
        "se_gaussian_mean",
        zero(sp.sqrt(sigma2 / s2) - ell / sp.sqrt(total)),
    )
    check(
        "se_gaussian_mean_derivative",
        zero(sp.diff(closed, x) - (-(x - m) / total * closed)),
    )
    # Double integral with equal means: E psi(U - V), U, V ~ N(m, s2).
    check("se_gaussian_double", zero(closed.subs(x, m).subs(s2, 2 * s2) - ell / sp.sqrt(ell**2 + 2 * s2)))


def moment_w(k, z):
    """M_k(z) = int_0^inf w^k exp(-z w - w^2 / 2) dw."""
    return mp.quad(lambda w: w**k * mp.e ** (-z * w - w * w / 2), [0, 1, 10, mp.inf])


def check_halfline_moments():
    for z in [mp.mpf(v) for v in ("-3.5", "-0.4", "0", "0.7", "2.9", "5.2", "11")]:
        m0 = moment_w(0, z)
        erfcx_form = mp.sqrt(mp.pi / 2) * mp.e ** (z * z / 2) * mp.erfc(z / mp.sqrt(2))
        check("erfcx_representation", abs(m0 - erfcx_form) <= TOLERANCE * abs(m0))
        m1, m2 = moment_w(1, z), moment_w(2, z)
        check("moment_recurrence_1", abs(m1 - (1 - z * m0)) <= TOLERANCE * max(abs(m1), mp.mpf(1)) * 10**10)
        check("moment_recurrence_2", abs(m2 - (m0 - z * m1)) <= TOLERANCE * max(abs(m2), mp.mpf(1)) * 10**10)
        if z > 0:
            tails = [mp.mpf(0)] * 4
            tail = mp.mpf(0)
            for j in range(4000, 0, -1):
                tail = j / (z + tail)
                if j <= 3:
                    tails[j] = tail
            check("continued_fraction_M0", abs(1 / (z + tails[1]) - m0) <= mp.mpf("1e-12") * m0)
            check(
                "continued_fraction_ratio",
                abs(m1 / m0 - tails[1]) <= mp.mpf("1e-12") * tails[1] and abs(m2 / m1 - tails[2]) <= mp.mpf("1e-12") * tails[2],
            )


def check_gaussian_matern_mean():
    """The half-line decomposition against quadrature for Matern-3/2 and 5/2."""

    def jet(name, ell_v, z):
        a = (mp.sqrt(3) if name == "M32" else mp.sqrt(5)) * abs(z) / ell_v
        if name == "M32":
            return (1 + a) * mp.e ** (-a)
        return (1 + a + a * a / 3) * mp.e ** (-a)

    def j_moments(x, m, s2, beta, kmax):
        s = mp.sqrt(s2)
        c = x - m
        z = c / s + beta * s
        density = mp.e ** (-c * c / (2 * s2)) / (s * mp.sqrt(2 * mp.pi))
        # J_0 = int_0^inf e^(-beta t) p(x + t) dt = p(x) s M_0(z)
        j = [density * s * moment_w(0, z)]
        if kmax >= 1:
            j.append(s2 * (density - beta * j[0]) - c * j[0])
        for n in range(1, kmax):
            j.append(s2 * (n * j[n - 1] - beta * j[n]) - c * j[n])
        return j, density

    for name, ell_v, x, m, s2 in [
        ("M32", mp.mpf("0.8"), mp.mpf("0.3"), mp.mpf("-0.2"), mp.mpf("0.5")),
        ("M52", mp.mpf("1.3"), mp.mpf("-0.6"), mp.mpf("0.4"), mp.mpf("0.9")),
        ("M32", mp.mpf("0.4"), mp.mpf("2.0"), mp.mpf("0"), mp.mpf("0.2")),
        ("M52", mp.mpf("0.5"), mp.mpf("3.1"), mp.mpf("0"), mp.mpf("0.3")),
    ]:
        beta = (mp.sqrt(3) if name == "M32" else mp.sqrt(5)) / ell_v
        kmax = 1 if name == "M32" else 2
        coefficient = [1, beta, beta * beta / 3]
        plus, _ = j_moments(x, m, s2, beta, kmax)
        minus, _ = j_moments(-x, -m, s2, beta, kmax)
        value = sum(coefficient[k] * (plus[k] + minus[k]) for k in range(kmax + 1))
        slope = mp.mpf(0)
        for k in range(kmax + 1):
            slope += coefficient[k] * beta * (plus[k] - minus[k])
            if k > 0:
                slope -= coefficient[k] * k * (plus[k - 1] - minus[k - 1])
        density = lambda u: mp.e ** (-((u - m) ** 2) / (2 * s2)) / mp.sqrt(2 * mp.pi * s2)
        mean_fn = lambda xx: mp.quad(lambda u: jet(name, ell_v, u - xx) * density(u), [-mp.inf, xx, mp.inf])
        reference = mean_fn(x)
        check(f"gaussian_matern_mean_{name}", abs(value - reference) <= TOLERANCE * 10**5 * abs(reference))
        reference_slope = mp.diff(mean_fn, x)
        check(
            f"gaussian_matern_slope_{name}",
            abs(slope - reference_slope) <= mp.mpf("1e-20") * max(abs(reference_slope), mp.mpf("1e-3")),
        )


def check_mixture_identity():
    nu = sp.symbols("nu", positive=True)
    c = sp.symbols("c", positive=True)
    x = sp.symbols("x", real=True)
    # int exp(nu x - c e^x) dx = Gamma(nu) c^(-nu) (substitute m = e^x).
    m = sp.symbols("m", positive=True)
    lhs = sp.integrate(m ** (nu - 1) * sp.exp(-c * m), (m, 0, sp.oo), conds="none")
    check("gamma_integral_log_substitution", zero(lhs - sp.gamma(nu) * c ** (-nu)))
    check("log_substitution_jacobian", zero(sp.diff(sp.exp(x), x) - sp.exp(x)))
    for nu_v in (mp.mpf(3) / 2, mp.mpf(5) / 2, mp.mpf(7) / 3):
        for r in (mp.mpf("0.1"), mp.mpf("1.3"), mp.mpf(4)):
            mixture = mp.quad(
                lambda mm: mm ** (nu_v - 1) * mp.e ** (-mm) / mp.gamma(nu_v) * mp.e ** (-nu_v * r * r / (2 * mm)),
                [0, nu_v, mp.inf],
            )
            a = mp.sqrt(2 * nu_v) * r
            matern = 2 ** (1 - nu_v) / mp.gamma(nu_v) * a**nu_v * mp.besselk(nu_v, a)
            check(f"matern_scale_mixture_nu_{mp.nstr(nu_v, 4)}", abs(mixture - matern) <= TOLERANCE * matern)
    # Half-integer closed forms agree with the jets.
    r = sp.symbols("r", positive=True)
    nu32, nu52 = sp.Rational(3, 2), sp.Rational(5, 2)
    for nu_h, expected in ((nu32, jets()["M32"][0]), (nu52, jets()["M52"][0])):
        a = sp.sqrt(2 * nu_h) * r
        bessel = 2 ** (1 - nu_h) / sp.gamma(nu_h) * a**nu_h * sp.besselk(nu_h, a)
        reference = expected.subs({d: r, ell: 1})
        check(
            f"matern_halfinteger_closed_form_{nu_h}",
            zero(sp.simplify(sp.expand_func(bessel) - reference)),
        )


def main():
    check_jets()
    check_product_covariance()
    check_box_mean_derivative()
    check_se_gaussian_mean()
    check_halfline_moments()
    check_gaussian_matern_mean()
    check_mixture_identity()
    return 0


if __name__ == "__main__":
    sys.exit(main())
