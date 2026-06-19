import sympy as sp


def test_oie_certificate_deficits_are_unit_invariant():
    ci_force, conv_tol, ci_var, unc_tol = sp.symbols(
        "ci_force conv_tol ci_var unc_tol", positive=True
    )
    candidate_force, candidate_var = sp.symbols(
        "candidate_force candidate_var", positive=True
    )
    non_ci_force, max_var = sp.symbols("non_ci_force max_var", positive=True)
    proposal_var, proposal_dist, trust_tol = sp.symbols(
        "proposal_var proposal_dist trust_tol", positive=True
    )
    s_force, s_energy, s_dist = sp.symbols(
        "s_force s_energy s_dist", positive=True
    )

    ci_deficit = sp.Max(ci_force / conv_tol, ci_var / unc_tol)
    candidate_deficit = sp.Max(
        candidate_force / conv_tol, candidate_var / unc_tol
    )
    chain_deficit = sp.Max(non_ci_force / conv_tol, max_var / unc_tol)
    proposal_deficit = sp.Max(
        proposal_var / unc_tol, proposal_dist / trust_tol
    )

    scaled_ci_deficit = sp.Max(
        (s_force * ci_force) / (s_force * conv_tol),
        (s_energy**2 * ci_var) / (s_energy**2 * unc_tol),
    )
    scaled_candidate_deficit = sp.Max(
        (s_force * candidate_force) / (s_force * conv_tol),
        (s_energy**2 * candidate_var) / (s_energy**2 * unc_tol),
    )
    scaled_chain_deficit = sp.Max(
        (s_force * non_ci_force) / (s_force * conv_tol),
        (s_energy**2 * max_var) / (s_energy**2 * unc_tol),
    )
    scaled_proposal_deficit = sp.Max(
        (s_energy**2 * proposal_var) / (s_energy**2 * unc_tol),
        (s_dist * proposal_dist) / (s_dist * trust_tol),
    )

    assert sp.simplify(scaled_ci_deficit - ci_deficit) == 0
    assert sp.simplify(scaled_candidate_deficit - candidate_deficit) == 0
    assert sp.simplify(scaled_chain_deficit - chain_deficit) == 0
    assert sp.simplify(scaled_proposal_deficit - proposal_deficit) == 0


def test_active_set_selector_chooses_larger_normalized_deficit():
    current_deficit, rejected_deficit, gap = sp.symbols(
        "current_deficit rejected_deficit gap", positive=True
    )

    assert (
        sp.simplify(
            sp.Max(rejected_deficit + gap, rejected_deficit)
            - (rejected_deficit + gap)
        )
        == 0
    )
    assert (
        sp.simplify(
            sp.Max(current_deficit, current_deficit + gap)
            - (current_deficit + gap)
        )
        == 0
    )


def test_saddle_candidate_certificate_excludes_stale_marker():
    candidate_force, candidate_var, conv_tol, unc_tol = sp.symbols(
        "candidate_force candidate_var conv_tol unc_tol", positive=True
    )
    marker_force, marker_var = sp.symbols(
        "marker_force marker_var", positive=True
    )

    candidate_deficit = sp.Max(
        candidate_force / conv_tol, candidate_var / unc_tol
    )

    assert sp.diff(candidate_deficit, marker_force) == 0
    assert sp.diff(candidate_deficit, marker_var) == 0


def test_ci_only_selector_keeps_variance_and_excludes_non_ci_force():
    non_ci_force, max_var, unc_tol, s_energy = sp.symbols(
        "non_ci_force max_var unc_tol s_energy", positive=True
    )
    chain_ci_only_deficit = max_var / unc_tol
    scaled_chain_ci_only_deficit = (
        s_energy**2 * max_var
    ) / (s_energy**2 * unc_tol)

    assert sp.simplify(
        scaled_chain_ci_only_deficit - chain_ci_only_deficit
    ) == 0
    assert sp.diff(chain_ci_only_deficit, non_ci_force) == 0
    assert sp.simplify(sp.diff(chain_ci_only_deficit, max_var) - 1 / unc_tol) == 0


def test_ci_only_terminal_sweep_certificate_is_local_to_saddle():
    ci_force, conv_tol, ci_var, unc_tol = sp.symbols(
        "ci_force conv_tol ci_var unc_tol", positive=True
    )
    non_ci_force, max_var = sp.symbols("non_ci_force max_var", positive=True)
    s_force, s_energy = sp.symbols("s_force s_energy", positive=True)

    terminal_ci_only_deficit = sp.Max(ci_force / conv_tol, ci_var / unc_tol)
    scaled_terminal_ci_only_deficit = sp.Max(
        (s_force * ci_force) / (s_force * conv_tol),
        (s_energy**2 * ci_var) / (s_energy**2 * unc_tol),
    )

    assert sp.simplify(
        scaled_terminal_ci_only_deficit - terminal_ci_only_deficit
    ) == 0
    assert sp.diff(terminal_ci_only_deficit, non_ci_force) == 0
    assert sp.diff(terminal_ci_only_deficit, max_var) == 0
