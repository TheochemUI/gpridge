# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Two resolved wells, a repeated basin and malformed path measurements."""

import numpy as np
import pytest

from gpridge import Observation, assess_traced_irc


def geometry(q):
    return np.array([[0.0, 0.0, 0.0], [0.0, 1.5, 0.0], [q, 0.0, 0.0]])


def double_well(x):
    q = x[2, 0]
    f = q * (q - 2)
    delta = x - geometry(q)
    grad = 40 * delta
    grad[2, 0] = 160 * f * (q - 1)
    return 20 * np.sum(delta**2) + 40 * f**2, grad


def run(oracle, forward, reverse, numbers=(8, 6, 1), **kwargs):
    return assess_traced_irc(
        oracle,
        numbers,
        np.ones(3),
        geometry(1),
        geometry(0),
        geometry(2),
        forward,
        reverse,
        0.005,
        **kwargs,
    )


@pytest.mark.parametrize("end", [0, 2])
def test_measured_ends_need_opposite_wells(end):
    requests = []

    def wells(x):
        requests.append(x)
        return double_well(x)

    report = run(wells, geometry(2), geometry(end))
    assert report["connected"] == report["graph_connected"] == (end == 0)
    assert (
        report["oracle_calls"]
        == len(requests)
        == sum(
            report[key]
            for key in (
                "deposit_calls",
                "forward_calls",
                "reverse_calls",
                "energy_calls",
            )
        )
    )
    np.testing.assert_array_equal(report["forward"], geometry(2))
    np.testing.assert_array_equal(report["reverse"], geometry(end))
    assert report["reactant_bonds"] != report["product_bonds"]


def measured(x):
    row = Observation()
    energy, gradient = double_well(x)
    row.R = x.reshape(1, -1)
    row.E = np.array([[energy]])
    row.G = gradient.reshape(1, -1)
    return row


def test_reuse_removes_only_the_two_exact_requests():
    def capture(forward, reverse):
        requests, checks = [], []

        def oracle(x):
            requests.append(x.tobytes())
            return double_well(x)

        def accept(label, x, columns):
            checks.append((label, x.tobytes(), columns.tobytes()))
            return True

        report = run(oracle, forward, reverse, check_minimum=accept)
        assert report["connected"] and report["oracle_calls"] == len(requests)
        return requests, checks, report

    left, right = geometry(2.0 + 2.0e-6), geometry(1.0e-6)
    old, first, baseline = capture(left, right)
    new, second, reused = capture(measured(left), measured(right))
    end_bits = {left.tobytes(), right.tobytes()}
    assert len(new) + 2 == len(old)
    assert new == [x for x in old if x not in end_bits]
    assert first == second and len(first) == 2
    for key in ("forward", "reverse", "product", "reactant"):
        assert baseline[key].tobytes() == reused[key].tobytes()
        assert baseline[key + "_eV"].hex() == reused[key + "_eV"].hex()


def test_measured_end_does_not_answer_for_a_neighbouring_deposit():
    wanted = geometry(2)
    neighbour = geometry(np.nextafter(2.0, 3.0))
    seen = []

    def oracle(x):
        seen.append(x.tobytes())
        return double_well(x)

    run(oracle, measured(neighbour), geometry(0))
    assert wanted.tobytes() in seen and neighbour.tobytes() not in seen


def test_inconsistent_irc_measurements_are_refused_before_any_call():
    def unused(x):
        pytest.fail("invalid measurement reached the oracle")

    for field in ("R", "E", "G"):
        valid = getattr(measured(geometry(0)), field)
        for bad in (np.zeros((2, 1)), np.full_like(valid, np.nan)):
            row = measured(geometry(0))
            setattr(row, field, bad)
            with pytest.raises(ValueError, match="one finite Observation"):
                run(unused, row, geometry(2))
    other = measured(geometry(2))
    other.E = np.array([[1.0]])
    with pytest.raises(ValueError, match="conflicting"):
        run(unused, measured(geometry(2)), other)


def test_rejects_incomplete_geometry_and_missing_radius_before_oracle():
    def unused(x):
        pytest.fail("invalid input reached the oracle")

    with pytest.raises(ValueError, match="one finite xyz"):
        run(unused, geometry(0)[:-1], geometry(2))
    with pytest.raises(ValueError, match="radius"):
        run(unused, geometry(0), geometry(2), (8, 97, 1))


def test_oracle_exception_survives_native_relaxation():
    def unavailable(x):
        raise LookupError("surface unavailable")

    with pytest.raises(LookupError, match="surface unavailable"):
        run(unavailable, geometry(0), geometry(2))


def test_observing_the_stencil_preserves_every_oracle_query():
    def sample(**options):
        requests = []

        def oracle(x):
            requests.append(x.tobytes())
            return double_well(x)

        report = run(oracle, geometry(2 + 2.0e-6), geometry(0), **options)
        assert report["connected"]
        assert report["oracle_calls"] == len(requests)
        return requests, report

    observed = []

    def accept(label, x, columns):
        observed.append((label, x.tobytes()))
        return True

    requests, plain = sample()
    checked, report = sample(check_minimum=accept)
    assert observed == [
        (name, plain[name].tobytes()) for name in ("forward", "reverse")
    ]
    assert checked == requests
    for key in plain:
        if isinstance(plain[key], np.ndarray):
            assert report[key].tobytes() == plain[key].tobytes()
        else:
            assert report[key] == plain[key]


@pytest.mark.parametrize("approve", [True, False])
def test_independent_stencil_precedes_final_match(approve):
    samples = []
    checks = []

    def oracle(x):
        samples.append(x.tobytes())
        return double_well(x)

    def check(label, x, columns):
        checks.append((label, x, columns))
        return label == "reverse" or len(checks) == 2 and approve

    start = geometry(2 + 2.0e-6)
    report = run(oracle, start, geometry(0), check_minimum=check)
    assert [label for label, _, _ in checks] == ["forward", "forward", "reverse"]
    np.testing.assert_array_equal(checks[0][1], start)
    assert not np.array_equal(start, report["forward"])
    assert abs(double_well(report["forward"])[1][2, 0]) <= 1.0e-4
    np.testing.assert_array_equal(checks[1][1], report["forward"])
    np.testing.assert_array_equal(checks[2][1], report["reverse"])
    for _, x, columns in checks:
        predicted = 40 * np.eye(9)
        predicted[6, 6] = 160 * (3 * (x[2, 0] - 1) ** 2 - 1 + 0.01**2)
        np.testing.assert_allclose(columns, predicted, rtol=1.0e-12, atol=0)
    assert report["oracle_calls"] == len(samples) == len(set(samples))
    assert (
        0
        < report["endpoint_stencil_calls"]
        <= report["forward_calls"] + report["reverse_calls"]
    )
    assert report["graph_connected"]
    assert report["connected"] is approve
    assert report["ambiguous"] is not approve


def test_stationary_rejection_is_not_measured_twice():
    checks = []

    def reject(label, x, columns):
        checks.append(label)
        return False

    report = run(double_well, geometry(0), geometry(2), check_minimum=reject)
    assert checks == ["forward", "reverse"]
    assert report["ambiguous"] and not report["connected"]


def test_independent_check_errors_are_not_classified_as_rejections():
    def unavailable(*args):
        raise LookupError("certificate unavailable")

    with pytest.raises(LookupError, match="certificate unavailable"):
        run(double_well, geometry(0), geometry(2), check_minimum=unavailable)
    with pytest.raises(TypeError, match="must return a bool"):
        run(double_well, geometry(0), geometry(2), check_minimum=lambda *args: 1)
    with pytest.raises(TypeError, match="must be callable"):
        run(double_well, geometry(0), geometry(2), check_minimum=True)
