from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_rff_model_does_not_allreduce_full_normal_equations():
    rff_model = (ROOT / "gpr/ml/RFFModel.cpp").read_text()

    assert "MPI_Allreduce" not in rff_model
    assert "Non-ScaLAPACK MPI builds use a compact Allreduce" not in rff_model


def test_cutlass_rff_design_uses_reduce_scatter_not_allreduce():
    design = (
        ROOT / "docs/orgmode/design/cutlass_rff_kernelinverse.org"
    ).read_text()

    assert "existing MPI Allreduce" not in design
    assert "rank 0 reduce" in design
    assert "BLACS scatter" in design


def test_meson_rejects_mpi_without_scalapack_backend():
    meson = (ROOT / "meson.build").read_text()
    options = (ROOT / "meson_options.txt").read_text()

    assert "use_mpi=true requires linalg_backend=scalapack" in meson
    assert "eigen backend to get RFF" not in options
