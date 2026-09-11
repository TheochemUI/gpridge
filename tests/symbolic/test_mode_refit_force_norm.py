"""Force-error and marginal RMS conventions for the refit decision."""

import json

import sympy as sp


def test_atomic_second_moment_is_the_covariance_trace():
    z = sp.Matrix(sp.symbols("z0:3", real=True))
    lower = sp.Matrix(3, 3, sp.symbols("a0:9", real=True))
    force = lower * z
    polynomial = sp.Poly(sp.expand(force.dot(force)), *z)
    second_moment = sum(
        coefficient
        for powers, coefficient in polynomial.terms()
        if sorted(powers) == [0, 0, 2]
    )
    covariance = lower * lower.T
    assert sp.simplify(second_moment - sp.trace(covariance)) == 0


def test_maximum_atomic_error_differs_from_total_error():
    force = sp.Matrix([sp.Rational(3, 4), 0, 0, -sp.Rational(3, 4), 0, 0])
    atomic_squared = [sum(force[i + j] ** 2 for j in range(3)) for i in (0, 3)]
    assert max(atomic_squared) < 1 < force.dot(force)


def test_maximum_atomic_rms_is_independent_of_repeated_atoms():
    variance = sp.Rational(1, 4)
    atomic_trace = 3 * variance
    assert atomic_trace < 1 < 2 * atomic_trace
    atoms = sp.Symbol("atoms", integer=True, positive=True)
    sigma = sp.Symbol("sigma", positive=True)
    assert sp.simplify(
        sp.sqrt(3 * atoms * sigma**2) / sp.sqrt(3 * sigma**2)
    ) == sp.sqrt(atoms)


if __name__ == "__main__":
    test_atomic_second_moment_is_the_covariance_trace()
    test_maximum_atomic_error_differs_from_total_error()
    test_maximum_atomic_rms_is_independent_of_repeated_atoms()
    print(
        json.dumps(
            {
                "checks": 3,
                "oracle_calls": 0,
                "scope": "marginal force RMS, not a simultaneous probability bound",
            }
        )
    )
