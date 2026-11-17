"""Compatibility checks for the standalone HPC grid-search bindings."""

import numpy as np
import pytest

import gpr_optim


def _covariance(points, lengthscale):
    delta = points[:, None] - points[None, :]
    return np.exp(-0.5 * delta**2 / lengthscale**2)


def test_pair_distance_binding_matches_the_two_atom_analytic_distance():
    coordinates = np.array([[0, 0, 0, 1, 0, 0], [0, 0, 0, 2, 0, 0]], dtype=float)
    config = gpr_optim.AtomsConfiguration()
    config.positions = coordinates[:1]
    config.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    config.id = np.array([[0, 1]], dtype=np.uint32)
    config.atomic_nrs = np.ones((1, 2), dtype=np.int32)
    gpr_optim.initialize_atoms_config(
        config, np.zeros(2, dtype=np.uint32), coordinates[:1], 5.0, 1
    )
    measured = gpr_optim.pair_distance_matrix(
        coordinates, coordinates, config, np.array([2.0])
    )
    # The full inverse-distance matrix has two off-diagonal entries per pair.
    expected = np.linalg.norm([[0.0, 0.25], [0.25, 0.0]])
    np.testing.assert_allclose(
        measured, [[0.0, expected], [expected, 0.0]], rtol=0, atol=1e-15
    )
    with pytest.raises(ValueError, match="lengthscales must be positive"):
        gpr_optim.pair_distance_matrix(
            coordinates, coordinates, config, np.array([0.0])
        )
    with pytest.raises(ValueError, match="coordinates must match"):
        gpr_optim.pair_distance_matrix(
            coordinates[:, :3], coordinates, config, np.array([2.0])
        )


def test_hpc_grid_search_bindings_execute_production_searches():
    points = np.linspace(-2.0, 2.0, 9)
    targets = np.sin(points)

    def ard_kernel(lengthscales, noise):
        del noise
        return _covariance(points, lengthscales[0])

    def bma_kernel(lengthscale, noise):
        del noise
        covariance = _covariance(points, lengthscale)
        return covariance, covariance, np.ones(points.size)

    gpr_optim.set_linalg_threads(1)
    ard = gpr_optim.ARDGridSearch(3, 2, 0, -1, 1, -6, -4)
    result = ard.search(targets, ard_kernel, n_pairtypes=1)
    assert result.valid()
    assert result.total_evaluations == 6
    assert len(result.best_lengthscales) == 1

    bma = gpr_optim.BayesianModelAveraging()
    bma.set_grid(-1, 1, 3, -6, -4, 2)
    bma.fit(targets, bma_kernel)
    prediction = bma.predict(targets, bma_kernel)

    weights = np.asarray(bma.weights())
    assert bma.total_models() == 6
    assert weights.shape == (6,)
    np.testing.assert_allclose(weights.sum(), 1.0)
    assert np.isfinite(prediction.mean).all()
    assert np.isfinite(prediction.variance).all()


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("family", ["ard", "bma"])
def test_grid_callback_errors_return_to_python(threads, family):
    gpr_optim.set_linalg_threads(threads)
    targets = np.sin(np.linspace(-2.0, 2.0, 9))

    def broken(*args):
        raise RuntimeError("covariance callback failed")

    with pytest.raises(RuntimeError, match="covariance callback failed"):
        if family == "ard":
            gpr_optim.ARDGridSearch(3, 2, 0).search(targets, broken, 1)
        else:
            model = gpr_optim.BayesianModelAveraging()
            model.set_grid(-1, 1, 3, -6, -4, 2)
            model.fit(targets, broken)


@pytest.mark.parametrize("threads", [1, 2])
def test_grid_results_agree_across_thread_budgets(threads):
    points = np.linspace(-2.0, 2.0, 9)
    targets = np.sin(points)

    def ard_kernel(lengthscales, noise):
        return _covariance(points, lengthscales[0])

    def bma_kernel(lengthscale, noise):
        covariance = _covariance(points, lengthscale)
        return covariance, covariance, np.ones(points.size)

    results = []
    for budget in (1, threads):
        gpr_optim.set_linalg_threads(budget)
        ard = gpr_optim.ARDGridSearch(3, 2, 0, -1, 1, -6, -4)
        search = ard.search(targets, ard_kernel, 1)
        model = gpr_optim.BayesianModelAveraging()
        model.set_grid(-1, 1, 3, -6, -4, 2)
        model.fit(targets, bma_kernel)
        prediction = model.predict(targets, bma_kernel)
        results.append((search, model.weights(), prediction))

    reference, candidate = results
    assert reference[0].total_evaluations == candidate[0].total_evaluations == 6
    np.testing.assert_allclose(
        reference[0].best_lengthscales,
        candidate[0].best_lengthscales,
        rtol=1e-12,
        atol=1e-12,
    )
    assert candidate[0].best_noise == reference[0].best_noise
    assert candidate[0].best_likelihood == pytest.approx(
        reference[0].best_likelihood, rel=1e-12, abs=1e-12
    )
    assert np.ptp(reference[1]) > 1e-3
    np.testing.assert_allclose(reference[1], candidate[1], rtol=1e-12, atol=1e-12)
    for field in ("mean", "variance"):
        np.testing.assert_allclose(
            getattr(reference[2], field),
            getattr(candidate[2], field),
            rtol=1e-12,
            atol=1e-12,
        )


def test_invalid_grid_and_covariance_are_rejected():
    with pytest.raises(ValueError, match="invalid ARD search grid"):
        gpr_optim.ARDGridSearch(n_ls_per_dim=1)
    model = gpr_optim.BayesianModelAveraging()
    with pytest.raises(ValueError, match="invalid model averaging grid"):
        model.set_grid(-1, 1, 1, -6, -4, 2)
    targets = np.ones(3)
    with pytest.raises(ValueError, match="needs a grid"):
        model.fit(targets, lambda *args: None)
    with pytest.raises(ValueError, match="kernel matrix"):
        gpr_optim.ARDGridSearch(2, 2, 0).search(targets, lambda *args: np.eye(2), 1)
    model.set_grid(-1, 1, 2, -6, -4, 2)
    with pytest.raises(ValueError, match="kernel matrix"):
        model.fit(targets, lambda *args: (np.eye(2), np.eye(2), np.ones(2)))
