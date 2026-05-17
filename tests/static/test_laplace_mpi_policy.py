from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _laplace_impl_text() -> str:
    paths = [
        ROOT / "gpr/ml/GaussianProcessRegression.cpp",
        ROOT / "gpr/ml/gp/Helpers.h",
        ROOT / "gpr/ml/gp/LaplacePosterior.cpp",
        ROOT / "gpr/ml/gp/LaplaceSlice.cpp",
    ]
    return "\n".join(path.read_text() for path in paths)


def test_laplace_mean_does_not_allreduce_pre_summed_rank_vectors():
    gpr = _laplace_impl_text()

    assert "MPI_Allreduce(MPI_IN_PLACE, local_mean.data()" not in gpr


def test_laplace_moments_reduce_factor_buffers_in_grid_order():
    helpers = (ROOT / "gpr/ml/gp/Helpers.h").read_text()
    posterior = (ROOT / "gpr/ml/gp/LaplacePosterior.cpp").read_text()
    laplace_impl = _laplace_impl_text()

    assert "reduce_laplace_factor_vectors_in_grid_order" in helpers
    assert "reduce_laplace_factor_vectors_in_grid_order" in posterior
    assert "MPI_Allreduce(MPI_IN_PLACE, values.data()" not in laplace_impl


def test_laplace_inla_prediction_uses_linalg_backend():
    inla = (ROOT / "gpr/ml/LaplaceINLA.cpp").read_text()

    assert '#include "gpr/linalg/Backend.h"' in inla
    assert "gpr::linalg::cholesky" in inla
    assert "gpr::linalg::forward_solve" in inla
    assert "gpr::linalg::back_solve" in inla
    assert "Eigen::LLT" not in inla
