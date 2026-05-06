from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_laplace_mean_does_not_allreduce_pre_summed_rank_vectors():
    gpr = (ROOT / "gpr/ml/GaussianProcessRegression.cpp").read_text()

    assert "MPI_Allreduce(MPI_IN_PLACE, local_mean.data()" not in gpr
