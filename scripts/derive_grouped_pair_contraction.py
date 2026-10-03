# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13,<2"]
# ///
"""Exact tied-group identities for the joint pair-distance kernel.

The group map is fixed and every tied length is positive. Pair Jacobians
are evaluated at fixed geometries where the inverse distances are smooth.
The formulas use independent left and right Jacobians and arbitrary
likelihood weights. They cover mixed derivatives across the two inputs,
which require no second derivative of either input's pair features.

These checks establish real-arithmetic identities. Regrouped binary64 sums
can round differently; no optimizer trajectory or walltime follows from
these identities. The full fine derivatives remain necessary for a test
that decides whether to release an individual member of a tied group.
"""

if not __debug__:
    raise RuntimeError("symbolic verification requires assertions; omit -O")

import sympy as sp


def require_zero(name, value):
    entries = list(value) if isinstance(value, sp.MatrixBase) else [value]
    for entry in entries:
        if sp.expand(entry) != 0:
            raise AssertionError(f"{name}: nonzero residual {entry}")


def matrix(name, rows, columns):
    return sp.Matrix(rows, columns, sp.symbols(f"{name}0:{rows * columns}", real=True))


def frobenius(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def statistics(weights, delta, left, right, pair_type, type_group):
    """Bucket S, g, h and M by a total map from fine types to groups."""
    groups = max(type_group) + 1
    dimensions = left.cols
    buckets = [
        [
            sp.S.Zero,
            sp.zeros(dimensions, 1),
            sp.zeros(dimensions, 1),
            sp.zeros(dimensions),
        ]
        for _ in range(groups)
    ]
    for feature, fine_type in enumerate(pair_type):
        bucket = buckets[type_group[fine_type]]
        weight = weights[fine_type]
        jl, jr = left[feature, :].T, right[feature, :].T
        bucket[0] += weight * delta[feature] ** 2
        bucket[1] += 2 * weight * delta[feature] * jl
        bucket[2] += 2 * weight * delta[feature] * jr
        bucket[3] += weight * jl * jr.T
    return buckets


def total(buckets):
    dimensions = buckets[0][1].rows
    result = [
        sp.S.Zero,
        sp.zeros(dimensions, 1),
        sp.zeros(dimensions, 1),
        sp.zeros(dimensions),
    ]
    for bucket in buckets:
        result = [a + b for a, b in zip(result, bucket, strict=True)]
    return result


def tile(kernel, g, h, mixed):
    return kernel * sp.Matrix.vstack(
        sp.Matrix([[1]]).row_join(h.T),
        (-g).row_join(-g * h.T + 2 * mixed),
    )


def length_derivative(kernel, value, g, h, bucket):
    distance, group_g, group_h, mixed = bucket
    correction = sp.Matrix.vstack(
        sp.Matrix([[0]]).row_join(-2 * group_h.T),
        (2 * group_g).row_join(2 * group_g * h.T + 2 * g * group_h.T - 4 * mixed),
    )
    return 2 * distance * value + kernel * correction


def fixture():
    # Repeated fine types, nonadjacent tied members and independent Jacobians.
    weights = sp.symbols("w0:3", positive=True)
    delta = sp.Matrix(sp.symbols("d0:4", real=True))
    left, right = matrix("jl", 4, 2), matrix("jr", 4, 2)
    pair_type = (0, 2, 1, 0)
    groups = (0, 1, 0)
    return weights, delta, left, right, pair_type, groups


def verify_spatial_blocks():
    weights, delta, left, right, pair_type, _ = fixture()
    x, y = matrix("x", 2, 1), matrix("y", 2, 1)
    varying_delta = delta + left * x - right * y
    distance = sum(weights[t] * varying_delta[f] ** 2 for f, t in enumerate(pair_type))
    kernel = sp.exp(-distance)
    point = dict.fromkeys([*x, *y], 0)
    _, g, h, mixed = total(
        statistics(weights, delta, left, right, pair_type, (0, 1, 2))
    )
    expected = tile(1, g, h, mixed)
    for a in range(3):
        for b in range(3):
            actual = kernel
            if a:
                actual = actual.diff(x[a - 1])
            if b:
                actual = actual.diff(y[b - 1])
            require_zero(
                "spatial derivative block",
                (actual / kernel).subs(point) - expected[a, b],
            )
    print("PASS: energy, gradient and mixed blocks differentiate the kernel")


def verify_length_differentials():
    weights, delta, left, right, pair_type, _ = fixture()
    fine = statistics(weights, delta, left, right, pair_type, (0, 1, 2))
    distance, g, h, mixed = total(fine)
    kernel = sp.exp(-distance)
    normalized = tile(1, g, h, mixed)
    for fine_type, weight in enumerate(weights):
        # d/d log(length_t) = -2 w_t d/dw_t, with w_t = length_t^-2.
        actual = (
            -2 * weight * normalized.diff(weight)
            + (-2 * weight * kernel.diff(weight) / kernel) * normalized
        )
        expected = length_derivative(1, normalized, g, h, fine[fine_type])
        require_zero("fine log-length differential", actual - expected)
    print("PASS: every log-length derivative retains its mixed pair product")


def verify_grouping_and_contractions():
    weights, delta, left, right, pair_type, _ = fixture()
    fine = statistics(weights, delta, left, right, pair_type, (0, 1, 2))
    _, g, h, mixed = total(fine)
    kernel = sp.symbols("kernel", positive=True)
    value = tile(kernel, g, h, mixed)
    fine_derivatives = [length_derivative(kernel, value, g, h, b) for b in fine]
    weight = matrix("W", 3, 3)
    ai, aj = matrix("ai", 3, 1), matrix("aj", 3, 1)
    for group_map in ((0, 1, 2), (0, 1, 0), (0, 0, 0), (1, 0, 1)):
        grouped = statistics(weights, delta, left, right, pair_type, group_map)
        for a, b in zip(total(grouped), total(fine), strict=True):
            require_zero("grouped total", a - b)
        for group, bucket in enumerate(grouped):
            members = [t for t, owner in enumerate(group_map) if owner == group]
            summed = total([fine[t] for t in members])
            for a, b in zip(bucket, summed, strict=True):
                require_zero("direct group accumulation", a - b)
            derivative = length_derivative(kernel, value, g, h, bucket)
            fine_sum = sum((fine_derivatives[t] for t in members), sp.zeros(3))
            require_zero("group derivative sum", derivative - fine_sum)
            s, gb, hb, mb = bucket
            p, q = weight[1:, 1:] * h, weight[1:, 1:].T * g
            contraction = 2 * s * frobenius(weight, value) + kernel * (
                -2 * (weight[0, 1:] * hb)[0]
                + 2 * (weight[1:, 0].T * gb)[0]
                + 2 * gb.dot(p)
                + 2 * q.dot(hb)
                - 4 * frobenius(weight[1:, 1:], mb)
            )
            require_zero(
                "Frobenius derivative contraction",
                frobenius(weight, derivative) - contraction,
            )
            left_factor, right_factor = (
                ai[0] - g.dot(ai[1:, :]),
                aj[0] + h.dot(aj[1:, :]),
            )
            quadratic = 2 * s * (ai.T * value * aj)[0] + kernel * (
                2 * gb.dot(ai[1:, :]) * right_factor
                - 2 * left_factor * hb.dot(aj[1:, :])
                - 4 * (ai[1:, :].T * mb * aj[1:, :])[0]
            )
            require_zero(
                "quadratic derivative contraction",
                (ai.T * derivative * aj)[0] - quadratic,
            )
            for channel in range(3):
                require_zero(
                    "diagonal group derivative",
                    derivative[channel, channel] - fine_sum[channel, channel],
                )
    print("PASS: four group maps preserve buckets and all derivative contractions")


def verify_tied_chain_rule():
    weights, delta, left, right, pair_type, groups = fixture()
    theta = sp.symbols("theta0:2", real=True)
    positive_weights = sp.symbols("v0:2", positive=True)
    substitutions = {weights[t]: positive_weights[groups[t]] for t in range(3)}
    fine = statistics(weights, delta, left, right, pair_type, (0, 1, 2))
    distance, g, h, mixed = total(fine)
    value = tile(1, g, h, mixed)
    grouped = statistics(weights, delta, left, right, pair_type, groups)
    tied_distance = distance.subs(substitutions)
    tied_value = value.subs(substitutions)
    membership = sp.Matrix(
        [[int(owner == group) for group in range(2)] for owner in groups]
    )
    fine_entries = sp.Matrix(
        [length_derivative(1, value, g, h, bucket)[1, 2] for bucket in fine]
    )
    for group, weight in enumerate(positive_weights):
        # Differentiation is performed after substituting tied positive weights.
        actual = (
            -2
            * weight
            * (tied_value.diff(weight) - tied_distance.diff(weight) * tied_value)
        )
        expected = length_derivative(1, value, g, h, grouped[group]).subs(substitutions)
        require_zero("tied kernel chain rule", actual - expected)
        require_zero(
            "membership transpose action",
            expected[1, 2] - (membership.T * fine_entries)[group].subs(substitutions),
        )
    direction = sp.Matrix(theta)
    fine_direction = membership * direction
    require_zero(
        "directional chain rule",
        (fine_entries.T * fine_direction)[0]
        - ((membership.T * fine_entries).T * direction)[0],
    )
    # Group sums lose the member contrasts used by a release decision.
    contrast = sp.Matrix([1, 0, -1])
    require_zero("unobservable member contrast", membership.T * contrast)
    if contrast == sp.zeros(3, 1):
        raise AssertionError("release contrast must be nonzero")
    print("PASS: tied derivatives use J^T and cannot replace fine release gradients")


def verify_masked_scatter():
    # M is the existing fixed fine-parameter mask. Its algebraic reduction
    # J^T M is distinct from the unrestricted tied derivative J^T.
    trace = matrix("trace", 3, 1)
    quadratic = matrix("quad", 3, 1)
    membership = sp.Matrix([[1, 0], [0, 1], [1, 0]])
    owners = (0, 1, 0)
    for bits in range(8):
        selected = [bool(bits & (1 << t)) for t in range(3)]
        mask = sp.diag(*(int(flag) for flag in selected))
        grouped_trace = membership.T * mask * trace
        scattered = sp.zeros(3, 1)
        for group in range(2):
            members = [t for t in range(3) if owners[t] == group and selected[t]]
            if members:
                scattered[members[0]] = grouped_trace[group]
        require_zero(
            "scatter uses a selected representative", mask * scattered - scattered
        )
        require_zero(
            "scatter is reduced exactly once", membership.T * scattered - grouped_trace
        )
        actual = membership.T * (scattered - mask * quadratic) / 2
        expected = membership.T * mask * (trace - quadratic) / 2
        require_zero("grouped trace and fine quadratic", actual - expected)
    print("PASS: all eight fine masks preserve J^T M and one representative per group")


def main():
    verify_spatial_blocks()
    verify_length_differentials()
    verify_grouping_and_contractions()
    verify_tied_chain_rule()
    verify_masked_scatter()


if __name__ == "__main__":
    main()
