"""Tests for Prior class Python bindings."""

import numpy as np
import pytest

import gpr_optim


class TestPriorGaussian:
    def test_construct(self):
        p = gpr_optim.PriorGaussian()
        assert isinstance(p, gpr_optim.PriorBase)

    def test_log_prior_known_value(self):
        p = gpr_optim.PriorGaussian()
        p.mu = 0.0
        p.s2 = 1.0
        x = np.array([[888.953211438594e-006, 888.953211438594e-006]])
        lp = p.calculate_log_prior(x)
        assert lp == pytest.approx(-1.83787785664716, rel=1e-10)

    def test_gradient_shape(self):
        p = gpr_optim.PriorGaussian()
        p.mu = 0.0
        p.s2 = 1.0
        x = np.array([[0.5, -0.3]])
        grad = p.calculate_log_prior_gradient(x)
        assert grad.shape == (1, 2)

    def test_properties(self):
        p = gpr_optim.PriorGaussian()
        p.mu = 1.5
        p.s2 = 2.0
        p.nu = 10.0
        assert p.mu == 1.5
        assert p.s2 == 2.0
        assert p.nu == 10.0


class TestPriorUnif:
    def test_log_prior_zero(self):
        p = gpr_optim.PriorUnif()
        x = np.array([[1.0, 2.0, 3.0]])
        assert p.calculate_log_prior(x) == 0.0

    def test_gradient_zero(self):
        p = gpr_optim.PriorUnif()
        x = np.array([[1.0, 2.0]])
        grad = p.calculate_log_prior_gradient(x)
        np.testing.assert_array_equal(grad, np.zeros((1, 2)))


class TestPriorT:
    def test_construct(self):
        p = gpr_optim.PriorT()
        assert isinstance(p, gpr_optim.PriorBase)

    def test_log_prior_finite(self):
        p = gpr_optim.PriorT()
        p.mu = 0.0
        p.s2 = 1.0
        p.nu = 4.0
        x = np.array([[0.5]])
        lp = p.calculate_log_prior(x)
        assert np.isfinite(lp)


class TestPriorLogNormal:
    def test_construct(self):
        p = gpr_optim.PriorLogNormal()
        assert isinstance(p, gpr_optim.PriorBase)


class TestPriorSqrtt:
    def test_construct(self):
        p = gpr_optim.PriorSqrtt()
        assert isinstance(p, gpr_optim.PriorBase)


class TestPriorLogUnif:
    def test_log_prior_finite(self):
        p = gpr_optim.PriorLogUnif()
        x = np.array([[1.0]])
        lp = p.calculate_log_prior(x)
        assert np.isfinite(lp)


class TestAllPriors:
    """Cross-cutting tests for all prior types."""

    @pytest.mark.parametrize(
        "cls",
        [
            gpr_optim.PriorGaussian,
            gpr_optim.PriorLogNormal,
            gpr_optim.PriorT,
            gpr_optim.PriorSqrtt,
            gpr_optim.PriorUnif,
            gpr_optim.PriorLogUnif,
        ],
    )
    def test_inherits_from_base(self, cls):
        p = cls()
        assert isinstance(p, gpr_optim.PriorBase)

    @pytest.mark.parametrize(
        "cls",
        [
            gpr_optim.PriorGaussian,
            gpr_optim.PriorLogNormal,
            gpr_optim.PriorT,
            gpr_optim.PriorSqrtt,
            gpr_optim.PriorUnif,
            gpr_optim.PriorLogUnif,
        ],
    )
    def test_gradient_shape_matches_input(self, cls):
        p = cls()
        p.mu = 0.0
        p.s2 = 1.0
        p.nu = 4.0
        x = np.array([[0.1, 0.2, 0.3]])
        grad = p.calculate_log_prior_gradient(x)
        assert grad.shape == x.shape
