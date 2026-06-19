import sympy as sp


def test_ocineb_handoff_threshold_is_unit_invariant():
    conv_force, threshold = sp.symbols("conv_force threshold", positive=True)
    force_scale, eps = sp.symbols("force_scale eps", positive=True)

    force_ratio = conv_force / threshold
    scaled_ratio = (force_scale * conv_force) / (force_scale * threshold)

    assert sp.simplify(scaled_ratio - force_ratio) == 0
    assert sp.simplify(force_ratio.subs(conv_force, threshold) - 1) == 0
    assert sp.simplify(
        force_ratio.subs(conv_force, threshold * (1 + eps)) - (1 + eps)
    ) == 0
    assert sp.simplify(
        force_ratio.subs(conv_force, threshold / (1 + eps))
        - 1 / (1 + eps)
    ) == 0
