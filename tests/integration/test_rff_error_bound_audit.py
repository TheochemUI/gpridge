import importlib.util
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "scripts/rff_error_bound_audit.py"


def _load():
    spec = importlib.util.spec_from_file_location("rff_error_bound_audit", MODULE)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_gaussian_frequency_moment_matches_spectral_variance():
    audit = _load()
    dimension = 7
    length_scale = 0.4
    second_moment = math.exp(
        audit.gaussian_frequency_moment_log(2, dimension, length_scale)
    )
    assert math.isclose(
        second_moment,
        2.0 * dimension / (length_scale * length_scale),
        rel_tol=2.0e-14,
    )


def test_derivative_bound_exposes_tls_infeasibility():
    audit = _load()
    report = audit.tls_audit()
    assumptions = report["assumptions"]
    assert assumptions["joint_rows"] == 110_296
    assert assumptions["descriptor_dimension"] == 990
    bounds = report["direct_kernel_derivative_bounds"]
    assert [bound["derivative_order"] for bound in bounds] == [0, 1, 2]
    assert bounds[0]["log10_features"] < bounds[1]["log10_features"]
    assert bounds[1]["log10_features"] < bounds[2]["log10_features"]
    # Even the optimistic direct derivative tolerance cannot enter the
    # production replacement gate, which requires 2D <= 110,296.
    assert report["rff_replacement_gate_log10_ratio"] > 14.0
    # Mapping entrywise error through the posterior inverse is stricter still.
    assert report["selected_posterior_log10_features"] > 38.0


def test_seeded_sample_errors_are_finite_and_reproducible():
    audit = _load()
    first = audit.empirical_derivative_errors(
        (64, 128),
        dimension=6,
        length_scale=0.5,
        domain_diameter=0.4,
        signal_variance=1.0,
        seed=9,
        points=4,
        coordinates=4,
    )
    second = audit.empirical_derivative_errors(
        (64, 128),
        dimension=6,
        length_scale=0.5,
        domain_diameter=0.4,
        signal_variance=1.0,
        seed=9,
        points=4,
        coordinates=4,
    )
    assert first == second
    for measurement in first:
        assert measurement["max_kernel_error"] >= 0.0
        assert math.isfinite(measurement["max_first_derivative_error"])
        assert math.isfinite(measurement["max_mixed_second_derivative_error"])
