# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Training-policy recipes and callback failures."""

from types import SimpleNamespace

import gpridge
import numpy as np
import pytest
from gpridge import (
    DefaultPolicy,
    DistanceDedupPolicy,
    FreezeHyperparametersPolicy,
    InvalidArgumentError,
    MinimizationConfig,
    SizeCapPolicy,
    VarianceThresholdPolicy,
    gp_minimize,
    initialize_atoms_config,
    potential_lj,
)
from gpridge.policy import farthest_point_indices


def _atoms():
    cfg = gpridge.AtomsConfiguration()
    cfg.positions = np.zeros((1, 6))
    cfg.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    cfg.id = np.array([[0, 1]], dtype=np.uint32)
    cfg.atomic_nrs = np.array([[18, 18]], dtype=np.int32)
    initialize_atoms_config(
        cfg, np.array([0, 0], dtype=np.uint32), cfg.positions.copy(), -1.0, 1
    )
    return cfg


def _config():
    config = MinimizationConfig()
    config.verbose = False
    config.max_iter = 2
    config.max_oracle_calls = 8
    config.gp_train_iter = 4
    config.n_initial_perturb = 1
    config.trust_radius = 1e-4
    config.max_move = 0.05
    config.conv_tol = 1e-8
    config.seed = 42
    return config


def _start():
    return np.array([0.0, 0.0, 0.0, 1.2, 0.0, 0.0])


def _oracle(positions):
    return potential_lj(positions, 2)


def _f64(value):
    return np.float64(value).tobytes()


def _same(left, right):
    return (
        left.oracle_calls == right.oracle_calls
        and left.converged == right.converged
        and left.total_iterations == right.total_iterations
        and _f64(left.e_final) == _f64(right.e_final)
        and np.asarray(left.x_final).tobytes() == np.asarray(right.x_final).tobytes()
        and np.asarray(left.g_final).tobytes() == np.asarray(right.g_final).tobytes()
        and np.asarray(left.energy_trajectory, dtype=np.float64).tobytes()
        == np.asarray(right.energy_trajectory, dtype=np.float64).tobytes()
    )


def test_farthest_point_order_and_ties():
    rows = [np.array([0.0]), np.array([0.2]), np.array([1.0]), np.array([1.0])]
    assert farthest_point_indices(rows, 2) == [0, 2]
    assert SizeCapPolicy(2).retain_training_rows(rows) == [0, 2]


def test_farthest_point_retention_handles_empty_and_undersized_sets():
    row = SimpleNamespace(positions=np.array([0.0, 1.0, 2.0]))
    assert farthest_point_indices([], 2) == []
    assert farthest_point_indices([row], 2) == [0]
    assert farthest_point_indices([row], 0) == []
    assert DefaultPolicy().retain_training_rows([row]) == [0]


@pytest.mark.parametrize(
    ("policy", "value", "error", "parameter"),
    [
        (SizeCapPolicy, True, TypeError, "max_size"),
        (SizeCapPolicy, 0, ValueError, "max_size"),
        (DistanceDedupPolicy, 0.0, ValueError, "min_distance"),
        (DistanceDedupPolicy, np.inf, ValueError, "min_distance"),
        (VarianceThresholdPolicy, -1.0, ValueError, "variance_threshold"),
        (VarianceThresholdPolicy, np.nan, ValueError, "variance_threshold"),
        (FreezeHyperparametersPolicy, 0.5, TypeError, "freeze_after_oracle_calls"),
        (FreezeHyperparametersPolicy, -1, ValueError, "freeze_after_oracle_calls"),
    ],
)
def test_training_policy_rejects_invalid_settings(policy, value, error, parameter):
    with pytest.raises(error, match=parameter):
        policy(value)


def test_training_policy_defers_to_the_engine_before_a_posterior_exists():
    state = SimpleNamespace(
        engine_would_call_oracle=False,
        engine_would_retrain=False,
        posterior_variance=np.nan,
        oracle_calls=0,
    )
    variance_policy = VarianceThresholdPolicy(1.0)
    assert not variance_policy.should_call_oracle(state)
    state.engine_would_call_oracle = True
    assert variance_policy.should_call_oracle(state)
    state.posterior_variance = 1.0
    assert not variance_policy.should_call_oracle(state)

    freeze_policy = FreezeHyperparametersPolicy(1)
    assert not freeze_policy.should_retrain_hyperparameters(state)
    state.engine_would_retrain = True
    assert freeze_policy.should_retrain_hyperparameters(state)
    state.oracle_calls = 1
    assert not freeze_policy.should_retrain_hyperparameters(state)


def test_distance_dedup_compares_rows_with_compatible_coordinates():
    policy = DistanceDedupPolicy(0.5)
    assert policy.select_training_points(
        [SimpleNamespace(positions=np.array([0.25, 0.25, 0.25]))],
        [np.array([0.0])],
    ) == [0]


def test_distance_keeps_a_point_at_the_boundary():
    policy = DistanceDedupPolicy(0.5)
    selected = policy.select_training_points(
        [{"positions": np.array([0.25])}, {"positions": np.array([0.5])}],
        [np.array([0.0])],
    )
    assert selected == [1]


def test_default_policy_matches_no_policy():
    atoms = _atoms()
    config = _config()
    start = _start()
    bare = gp_minimize(_oracle, start, atoms, config)
    explicit = gp_minimize(_oracle, start, atoms, config, DefaultPolicy())
    assert _same(bare, explicit)
    assert bare.oracle_calls > 0
    assert np.isfinite(bare.e_final)


def test_recipes_change_the_minimizer():
    atoms = _atoms()
    config = _config()
    start = _start()
    bare = gp_minimize(_oracle, start, atoms, config)

    capped = gp_minimize(_oracle, start, atoms, config, SizeCapPolicy(1))
    assert np.isfinite(capped.e_final)
    assert not _same(bare, capped)

    deduped = gp_minimize(_oracle, start, atoms, config, DistanceDedupPolicy(10.0))
    assert np.isfinite(deduped.e_final)
    assert not _same(bare, deduped)

    gated = gp_minimize(_oracle, start, atoms, config, VarianceThresholdPolicy(1.0e6))
    assert gated.oracle_calls < bare.oracle_calls

    class CountingFreeze(FreezeHyperparametersPolicy):
        def __init__(self):
            super().__init__(0)
            self.asked = 0
            self.allowed = 0

        def should_retrain_hyperparameters(self, state):
            self.asked += 1
            answer = super().should_retrain_hyperparameters(state)
            self.allowed += int(answer)
            return answer

    counter = CountingFreeze()
    frozen = gp_minimize(_oracle, start, atoms, config, counter)
    assert counter.asked > 0
    assert counter.allowed == 0
    assert np.isfinite(frozen.e_final)


def test_policy_owner_is_dropped_without_the_gil():
    import threading

    errors = []

    def worker():
        released = []

        class Probe:
            def retain_training_rows(self, rows):
                return list(range(len(rows)))

            def __del__(self):
                released.append(object())

        try:
            dimer = gpridge.AtomicDimer()
            dimer.set_training_policy(Probe())
            gpridge._core._drop_training_policy_without_gil(dimer)
            if not released:
                errors.append("owner was not destroyed")
        except Exception as exc:  # noqa: BLE001
            errors.append(repr(exc))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []


def test_callbacks_that_allocate_do_not_crash():
    released = []

    class Box:
        def __del__(self):
            released.append(1)

    def oracle(positions):
        Box()
        return _oracle(positions)

    class Policy(DefaultPolicy):
        def should_call_oracle(self, state):
            Box()
            return bool(state.engine_would_call_oracle)

    result = gp_minimize(oracle, _start(), _atoms(), _config(), Policy())
    assert result.oracle_calls > 0
    assert released


def test_a_raising_callback_is_an_argument_error():
    class Policy:
        def should_call_oracle(self, state):
            del state
            raise RuntimeError("no oracle")

    with pytest.raises(InvalidArgumentError, match="no oracle"):
        gp_minimize(_oracle, _start(), _atoms(), _config(), Policy())


def test_a_wrong_return_is_an_argument_error():
    class Policy:
        def should_call_oracle(self, state):
            del state
            return "yes"

    with pytest.raises(InvalidArgumentError, match="bool"):
        gp_minimize(_oracle, _start(), _atoms(), _config(), Policy())


def test_a_policy_without_a_method_is_an_argument_error():
    with pytest.raises(InvalidArgumentError, match="should_call_oracle"):
        gp_minimize(_oracle, _start(), _atoms(), _config(), object())


def test_policy_owner_survives_interpreter_shutdown():
    import subprocess
    import sys

    released = []

    class LiveProbe:
        def retain_training_rows(self, rows):
            return list(range(len(rows)))

        def __del__(self):
            released.append(1)

    gpridge._core._stash_training_policy_for_atexit(LiveProbe())
    assert released == []
    gpridge._core._stash_training_policy_for_atexit(None)
    assert released == [1]

    dimer = gpridge.AtomicDimer()
    dimer.set_training_policy(LiveProbe())
    assert released == [1]
    dimer.set_training_policy(None)
    assert released == [1, 1]

    # Case 1: C++ static holder outlives Py_FinalizeEx(); ReleasePythonPolicy
    # runs at C++ atexit when Py_IsInitialized() == 0 and must not segfault.
    atexit_code = (
        "import gpridge\n"
        "class Probe:\n"
        "    def should_call_oracle(self, state):\n"
        "        return True\n"
        "gpridge._core._stash_training_policy_for_atexit(Probe())\n"
        "print('STASHED_OK')\n"
    )
    proc_atexit = subprocess.run(
        [sys.executable, "-c", atexit_code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_atexit.returncode == 0, proc_atexit.stderr
    assert "STASHED_OK" in proc_atexit.stdout

    # Case 2: Module-global AtomicDimer with a reference cycle through its
    # Python policy is collected during Py_FinalizeEx() teardown.
    finalizing_code = (
        "import gpridge\n"
        "class CyclicProbe:\n"
        "    def __init__(self, dimer):\n"
        "        self.dimer = dimer\n"
        "    def retain_training_rows(self, rows):\n"
        "        return list(range(len(rows)))\n"
        "GLOBAL_DIMER = gpridge.AtomicDimer()\n"
        "GLOBAL_DIMER.set_training_policy(CyclicProbe(GLOBAL_DIMER))\n"
        "print('GLOBAL_DIMER_OK')\n"
    )
    proc_finalizing = subprocess.run(
        [sys.executable, "-c", finalizing_code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_finalizing.returncode == 0, proc_finalizing.stderr
    assert "GLOBAL_DIMER_OK" in proc_finalizing.stdout


def test_training_policy_howto_doc_examples_execute():
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    script = root / "scripts" / "run_doc_examples.py"
    page = root / "docs" / "orgmode" / "howto" / "training_policy.org"
    cmd = [
        sys.executable,
        str(script),
        str(page),
        "--strict",
        "--python",
        sys.executable,
    ]
    build_dir = os.environ.get("GPRIDGE_BUILD_DIR")
    if build_dir:
        cmd += ["--build-dir", build_dir]
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=180, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "4 run, 0 skipped" in result.stdout, result.stdout


def test_lj_cluster_retrains_at_most_post_design_oracle_calls():
    cfg = gpridge.AtomsConfiguration()
    cfg.positions = np.zeros((1, 9))
    cfg.is_frozen = np.zeros((1, 3), dtype=np.uint8)
    cfg.id = np.array([[0, 1, 2]], dtype=np.uint32)
    cfg.atomic_nrs = np.array([[18, 18, 18]], dtype=np.int32)
    initialize_atoms_config(
        cfg, np.array([0, 0, 0], dtype=np.uint32), cfg.positions.copy(), -1.0, 1
    )

    class CountingPolicy(DefaultPolicy):
        def __init__(self):
            super().__init__()
            self.retrains = 0

        def should_retrain_hyperparameters(self, state):
            answer = super().should_retrain_hyperparameters(state)
            self.retrains += int(answer)
            return answer

    config = MinimizationConfig()
    config.verbose = False
    counter = CountingPolicy()
    start = np.array([0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.6, 1.05, 0.0])
    result = gp_minimize(
        lambda positions: potential_lj(positions, 3),
        start,
        cfg,
        config,
        counter,
    )
    design_calls = 1 + config.n_initial_perturb
    assert result.converged
    assert counter.retrains <= result.oracle_calls - design_calls


def test_six_coordinate_quadratic_converges_in_at_most_three_oracle_calls():
    target = np.array([-0.03, 0.0, 0.0, 1.03, 0.0, 0.0])
    start = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])

    def quadratic(positions):
        diff = np.asarray(positions, dtype=np.float64) - target
        return 0.5 * float(np.dot(diff, diff)), diff

    config = MinimizationConfig()
    config.verbose = False
    config.n_initial_perturb = 0
    result = gp_minimize(quadratic, start, _atoms(), config)
    assert result.converged
    assert result.oracle_calls <= 3


def test_freeze_policy_leaves_hyperparameter_refits_at_zero():
    class NeverRetrainPolicy(DefaultPolicy):
        def __init__(self):
            super().__init__()
            self.retrain_queries = 0
            self.seen_refits = []

        def should_retrain_hyperparameters(self, state):
            self.retrain_queries += 1
            self.seen_refits.append(state.hyperparameter_refits)
            return False

        def should_call_oracle(self, state):
            self.seen_refits.append(state.hyperparameter_refits)
            return super().should_call_oracle(state)

    config = MinimizationConfig()
    config.verbose = False
    config.n_initial_perturb = 0
    config.max_oracle_calls = 6
    policy = NeverRetrainPolicy()
    gp_minimize(_oracle, _start(), _atoms(), config, policy)
    assert policy.retrain_queries >= 2
    assert all(r == 0 for r in policy.seen_refits)


def test_lj_pair_and_trimer_converge_within_six_oracle_calls():
    pair_atoms = _atoms()
    pair_start = np.array([0.0, 0.0, 0.0, 1.4, 0.0, 0.0])
    for tol in (1.0e-2, 5.0e-3, 1.0e-3):
        config = MinimizationConfig()
        config.conv_tol = tol
        config.verbose = False
        config.n_initial_perturb = 0
        res = gp_minimize(_oracle, pair_start, pair_atoms, config)
        assert res.converged
        assert res.oracle_calls <= 6
        assert res.total_iterations > res.oracle_calls

    trimer_cfg = gpridge.AtomsConfiguration()
    trimer_cfg.positions = np.zeros((1, 9))
    trimer_cfg.is_frozen = np.zeros((1, 3), dtype=np.uint8)
    trimer_cfg.id = np.array([[0, 1, 2]], dtype=np.uint32)
    trimer_cfg.atomic_nrs = np.array([[18, 18, 18]], dtype=np.int32)
    initialize_atoms_config(
        trimer_cfg,
        np.array([0, 0, 0], dtype=np.uint32),
        trimer_cfg.positions.copy(),
        -1.0,
        1,
    )
    trimer_start = np.array([0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.6, 1.05, 0.0])
    config = MinimizationConfig()
    config.conv_tol = 5.0e-3
    config.verbose = False
    config.n_initial_perturb = 0
    res_tri = gp_minimize(
        lambda positions: potential_lj(positions, 3),
        trimer_start,
        trimer_cfg,
        config,
    )
    assert res_tri.converged
    assert res_tri.oracle_calls <= 6
    assert res_tri.total_iterations > res_tri.oracle_calls


def test_trust_exit_truncates_to_boundary_and_reject_rolls_back():
    class RejectExitPolicy(DefaultPolicy):
        def __init__(self):
            super().__init__()
            self.exit_distances = []

        def should_call_oracle(self, state):
            if state.role == "trust_exit":
                self.exit_distances.append(state.distance_to_training)
                return False
            return True

    config = MinimizationConfig()
    config.verbose = False
    config.n_initial_perturb = 0
    config.trust_radius = 0.015
    config.max_move = 0.2
    config.max_iter = 5
    policy = RejectExitPolicy()
    start = np.array([0.0, 0.0, 0.0, 1.4, 0.0, 0.0])
    result = gp_minimize(_oracle, start, _atoms(), config, policy)
    assert len(policy.exit_distances) == 1
    assert policy.exit_distances[0] == pytest.approx(config.trust_radius, abs=1e-6)
    assert result.oracle_calls == 1
    assert np.allclose(result.x_final, start)


def test_invalid_initial_oracle_and_max_training_points_retention():
    calls = [0]

    def nan_first_oracle(positions):
        calls[0] += 1
        if calls[0] == 1:
            return float("nan"), np.full_like(positions, np.nan, dtype=np.float64)
        return _oracle(positions)

    config = MinimizationConfig()
    config.verbose = False
    config.n_initial_perturb = 2
    config.perturb_scale = 0.05
    config.max_training_points = 3
    res = gp_minimize(
        nan_first_oracle,
        np.array([0.0, 0.0, 0.0, 1.4, 0.0, 0.0]),
        _atoms(),
        config,
    )
    assert res.converged
    assert np.isfinite(res.e_final)
    assert all(np.isfinite(e) for e in res.energy_trajectory)


def test_near_coincident_opposite_gradients_do_not_converge_from_averaged_row():
    evaluations = []

    def cancelling_pair(positions):
        x = np.asarray(positions, dtype=np.float64).copy()
        idx = len(evaluations) + 1
        g = np.zeros(6, dtype=np.float64)
        g[3] = 1.0 if idx == 1 else -1.0
        energy = 1.0 if idx == 1 else (0.5 if idx == 2 else 2.0)
        evaluations.append((x, energy, g))
        return energy, g

    config = MinimizationConfig()
    config.verbose = False
    config.n_initial_perturb = 1
    config.perturb_scale = 1.0e-7
    config.max_iter = 1
    config.max_oracle_calls = 3

    res = gp_minimize(
        cancelling_pair,
        np.array([0.0, 0.0, 0.0, 1.4, 0.0, 0.0]),
        _atoms(),
        config,
    )
    assert not res.converged
    assert res.oracle_calls == 3
    assert res.e_final == 0.5
    assert res.g_final[3] == -1.0
    assert any(
        np.array_equal(x, res.x_final)
        and e == res.e_final
        and np.array_equal(g, res.g_final)
        for x, e, g in evaluations
    )


def test_policy_hooks_share_inner_step_iteration_scale():
    events = []

    class ScaleRecorder(DefaultPolicy):
        def should_call_oracle(self, state):
            if state.role != "initial_design":
                events.append(("oracle", state.iteration))
            return True

        def should_retrain_hyperparameters(self, state):
            events.append(("retrain", state.iteration))
            return True

    config = MinimizationConfig()
    config.verbose = False
    config.n_initial_perturb = 0
    config.trust_radius = 0.03
    config.max_move = 0.01
    config.max_iter = 4

    res = gp_minimize(
        _oracle,
        np.array([0.0, 0.0, 0.0, 1.4, 0.0, 0.0]),
        _atoms(),
        config,
        ScaleRecorder(),
    )

    oracle_iters = [it for kind, it in events if kind == "oracle"]
    retrain_iters = [it for kind, it in events if kind == "retrain"]
    assert len(retrain_iters) >= 3
    assert len(oracle_iters) >= 3
    assert retrain_iters[0] == 0
    last_oracle = None
    for kind, it in events:
        if kind == "oracle":
            last_oracle = it
        elif last_oracle is not None:
            assert it == last_oracle
    assert retrain_iters[-1] > len(retrain_iters)
    assert retrain_iters[-1] <= res.total_iterations


def test_minimization_config_max_inner_steps_override():
    default_cfg = MinimizationConfig()
    assert default_cfg.n_initial_perturb == 4
    assert default_cfg.max_inner_steps == 200

    config = MinimizationConfig()
    config.verbose = False
    config.n_initial_perturb = 1
    config.perturb_scale = 0.1
    config.trust_radius = 100.0
    config.max_move = 0.005
    config.conv_tol = -1.0
    config.max_iter = 1
    config.max_inner_steps = 2

    res = gp_minimize(
        _oracle, np.array([0.0, 0.0, 0.0, 1.8, 0.0, 0.0]), _atoms(), config
    )

    assert not res.converged
    assert res.oracle_calls == 2
    assert res.total_iterations == 2

    config.max_inner_steps = 5
    res_five = gp_minimize(
        _oracle, np.array([0.0, 0.0, 0.0, 1.8, 0.0, 0.0]), _atoms(), config
    )
    assert not res_five.converged
    assert res_five.oracle_calls == 2
    assert res_five.total_iterations == 5

    for bad_steps in (0, -1):
        config.max_inner_steps = bad_steps
        with pytest.raises(InvalidArgumentError, match="max_inner_steps"):
            gp_minimize(
                _oracle,
                np.array([0.0, 0.0, 0.0, 1.8, 0.0, 0.0]),
                _atoms(),
                config,
            )


def test_minimize_request_max_inner_steps_and_gp_minimize_clears_request():
    import gpridge._core as core
    from gpridge import minimize_request_max_inner_steps

    assert "minimize_request_max_inner_steps" in gpridge.__all__
    assert minimize_request_max_inner_steps is core.minimize_request_max_inner_steps

    with pytest.raises(InvalidArgumentError, match="max_inner_steps"):
        minimize_request_max_inner_steps(0)
    with pytest.raises(InvalidArgumentError, match="max_inner_steps"):
        minimize_request_max_inner_steps(-2)

    # gp_minimize uses MinimizationConfig.max_inner_steps and consumes/clears
    # any pending C-API request on the thread.
    minimize_request_max_inner_steps(3)
    cfg = MinimizationConfig()
    cfg.verbose = False
    cfg.max_iter = 1
    cfg.max_inner_steps = 5
    cfg.n_initial_perturb = 1
    cfg.perturb_scale = 0.1
    cfg.trust_radius = 100.0
    cfg.max_move = 0.005
    cfg.conv_tol = -1.0
    res = gp_minimize(_oracle, np.array([0.0, 0.0, 0.0, 1.8, 0.0, 0.0]), _atoms(), cfg)
    assert res.total_iterations == 5
