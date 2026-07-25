import importlib.util
from pathlib import Path
from types import ModuleType


ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "scripts/profile_d016_maplbfgs_hssvd_cachegrind.py"


def _load_profile() -> ModuleType:
    spec = importlib.util.spec_from_file_location("d016_cachegrind_profile", PROFILE)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ACCEPTED_TAIL = """
Outer relaxation iteration: 12
Final convergence obtained after 13 relaxation phases (total number of image evaluations: 23).
Elapsed time: 4.93079s
Phase timing summary:
 Accurate potential: 2.7167s across 26 calls
 GP optimize: 2.17142s across 13 calls
 GP fixed-theta refresh: 0s across 0 calls
 GP predict: 0.00676994s across 341 calls
 Other/control: 0.0359021s
-7.18349
"""


def test_profile_metrics_accept_current_d016_parity_tail() -> None:
    profile = _load_profile()

    metrics = profile.parse_profile_metrics(ACCEPTED_TAIL)

    assert metrics.evals == 23
    assert metrics.accurate_calls == 26
    assert metrics.outer_iters == 12
    assert metrics.internal_wall_s == 4.93079
    assert metrics.endpoint_ev == -7.18349
    assert (
        profile.parity_violation(
            metrics,
            max_evals=23,
            max_accurate_calls=26,
            max_outer_iters=12,
            max_internal_wall_s=None,
        )
        is None
    )


def test_profile_metrics_reject_overrun_tail() -> None:
    profile = _load_profile()
    overrun_tail = (
        ACCEPTED_TAIL.replace(
            "total number of image evaluations: 23",
            "total number of image evaluations: 26",
        )
        .replace(
            "Accurate potential: 2.7167s across 26 calls",
            "Accurate potential: 2.7167s across 27 calls",
        )
        .replace(
            "Outer relaxation iteration: 12",
            "Outer relaxation iteration: 13",
        )
    )

    metrics = profile.parse_profile_metrics(overrun_tail)

    assert (
        profile.parity_violation(
            metrics,
            max_evals=23,
            max_accurate_calls=26,
            max_outer_iters=12,
            max_internal_wall_s=None,
        )
        == "evals=26 exceeds max_evals=23"
    )


def test_profile_metrics_reject_internal_wall_regression() -> None:
    profile = _load_profile()
    metrics = profile.parse_profile_metrics(ACCEPTED_TAIL)

    assert (
        profile.parity_violation(
            metrics,
            max_evals=23,
            max_accurate_calls=26,
            max_outer_iters=12,
            max_internal_wall_s=4.0,
        )
        == "internal_wall_s=4.93079 exceeds max_internal_wall_s=4.0"
    )


def test_profile_parser_defaults_to_d016_parity_gate() -> None:
    profile = _load_profile()

    args = profile.build_parser().parse_args([])

    assert args.max_evals == 23
    assert args.max_accurate_calls == 26
    assert args.max_outer_iters == 12
    assert args.max_internal_wall_s is None
