#!/usr/bin/env python3
"""Regression tests for the bindings parity checker."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_bindings_parity import julia_struct_fields  # noqa: E402


def test_julia_struct_field_ending_in_end_keeps_the_struct_open() -> None:
    text = """struct ModelConfig
    use_ff_prior_mean::Cint
    use_hssvd_backend::Cint
    report_level::Cint
end

struct NebConfig
    mode::Cint
end
"""
    assert julia_struct_fields(text) == {
        "ModelConfig": ["use_ff_prior_mean", "use_hssvd_backend", "report_level"],
        "NebConfig": ["mode"],
    }


def test_julia_struct_closed_by_a_commented_end_line() -> None:
    text = """struct AtomsConfig
    n_moving::Cint
end  # AtomsConfig

struct ModelConfig
    use_hssvd_backend::Cint
end
"""
    assert julia_struct_fields(text) == {
        "AtomsConfig": ["n_moving"],
        "ModelConfig": ["use_hssvd_backend"],
    }
