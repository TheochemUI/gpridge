# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers

"""The dual HS-SVD docs name the eigensolve the code runs."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

ACCURATE = (
    "factorizeKernelLapackRrr, which calls fastAllEigenpairs: "
    "cuSOLVER syevd on one MPI rank when that library loads, otherwise "
    "Eigen teamDivideConquerEigen. The option name is historical; this "
    "path does not call LAPACK dsyevr_. false calls factorizeKernel, "
    "which uses timedSymmetricEigen only."
)


def _text(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_catalogue_and_generated_pages_name_fast_all_eigenpairs():
    for relative in (
        "schema/option_surfaces.toml",
        "docs/cli_reference.md",
        "docs/cli_reference_gprd.md",
        "docs/orgmode/reference/config_keys.org",
    ):
        text = _text(relative)
        assert ACCURATE in text, relative
        assert "Use LAPACK RRR" not in text, relative


def test_numerics_and_hssvd_pages_name_the_real_path_and_c_api():
    numerics = _text("docs/orgmode/explanation/methods/numerics.org")
    assert "does not call LAPACK =dsyevr_=" in numerics
    assert "timedSymmetricEigen" in numerics
    assert "gpr_model_set_hssvd_backend=" in numerics
    assert "use_hssvd_backend=" in numerics
    assert "ABI 1.19" in numerics
    assert "GPR_HSSVD_BACKEND_CHOLESKY=" in numerics
    assert "C API has no switch" not in numerics
    assert "909c3c085" not in numerics

    hssvd = _text("docs/orgmode/howto/hssvd.org")
    assert "gpr_model_set_hssvd_backend=" in hssvd
    assert "use_hssvd_backend=" in hssvd
    assert "ABI 1.19" in hssvd
    assert "neither call uses LAPACK =dsyevr_=" in hssvd
    assert "GPModel%set_hssvd_backend" in hssvd
    assert "model_set_hssvd_backend" in hssvd
    assert "Model::set_hssvd_backend" in hssvd
    assert "C API has no switch" not in hssvd
    assert "909c3c085" not in hssvd


def test_design_page_does_not_assign_syevd_to_factorize_kernel():
    design = _text("docs/design/linalg-backend.md")
    assert (
        "`factorizeKernel` | `timedSymmetricEigen` only" in design
    )
    assert "No LAPACK `dsyevr_`" in design


def test_nwchem_note_does_not_claim_a_current_dsyevr_clash():
    note = _text("docs/cli_overrides.toml")
    assert "clashed with the old `dsyevr_` dual eigensolve" in note
    assert "that clash with the dual-RRR eigensolve" not in note
    generated = _text("docs/cli_reference.md")
    assert "clashed with the old `dsyevr_` dual eigensolve" in generated
