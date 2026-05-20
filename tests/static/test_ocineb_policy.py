import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _read(path: str) -> str:
    return (ROOT / path).read_text()


def _between(text: str, start: str, end: str) -> str:
    return text.split(start, 1)[1].split(end, 1)[0]


def _has_default(text: str, ctype: str, field: str, value: str) -> bool:
    return (
        re.search(rf"\b{ctype}\s+{field}\s*=\s*{re.escape(value)}\s*;", text)
        is not None
    )


def test_ocineb_defaults_are_consistent_between_config_and_cli():
    header = _read("gpr/neb/OCINEBController.h")
    main_neb = _read("main_neb.cpp")

    expected = [
        ("long", "max_steps", "mmf_max_steps", "1000"),
        ("long", "ci_stability_count", "mmf_ci_stability", "5"),
        ("double", "angle_tol", "mmf_angle_tol", "0.85"),
        ("int", "dimer_max_phases", "mmf_max_phases", "1000"),
    ]
    for ctype, config_field, cli_field, value in expected:
        assert _has_default(header, ctype, config_field, value)
        assert _has_default(main_neb, ctype, cli_field, value)


def test_ocineb_dimer_parameters_keep_tight_active_distance():
    controller = _read("gpr/neb/OCINEBController.cpp")
    build_params = _between(
        controller,
        "gpr::InputParameters buildDimerParameters",
        "bool isRank0",
    )

    assert "parameters.actdist_fro.value = 1.0;" in build_params
    assert "parameters.actdist_fro.value = 30.3;" not in build_params


def test_gpneb_does_not_pre_gate_ocineb_hook_on_legacy_force_threshold():
    gpneb_h = _read("gpr/neb/GPNEB.h")
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    hook_block = _between(
        gpneb_cpp,
        "Per-outer-iter hook",
        "if (hook_converged) {",
    )

    assert "mmf_force_threshold" not in gpneb_h
    assert "mmf_force_threshold" not in hook_block
    assert "mmf_gate" not in hook_block
    assert "config.outer_iter_hook && session && ci_active" in hook_block
