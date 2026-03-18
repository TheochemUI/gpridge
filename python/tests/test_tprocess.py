# SPDX-License-Identifier: MIT
# Copyright (c) 2022 Theochem @ Haskoli Islands
# See LICENSE for details.

"""Tests for StudentTProcessRegression Python bindings."""

import numpy as np
import pytest

import gpr_optim


class TestStudentTProcess:
    def test_construction(self):
        tp = gpr_optim.StudentTProcessRegression()
        assert tp.get_hyperprior_a() == pytest.approx(1e-20)
        assert tp.get_hyperprior_b() == pytest.approx(1e-20)

    def test_hyperprior_params(self):
        tp = gpr_optim.StudentTProcessRegression()
        tp.set_hyperprior_parameters(1.5, 2.5)
        assert tp.get_hyperprior_a() == pytest.approx(1.5)
        assert tp.get_hyperprior_b() == pytest.approx(2.5)

    def test_inherits_gp_methods(self):
        """TP should have all GP methods via inheritance."""
        tp = gpr_optim.StudentTProcessRegression()
        assert hasattr(tp, "initialize")
        assert hasattr(tp, "optimize")
        assert hasattr(tp, "calculate_potential")
        assert hasattr(tp, "calculate_variance")
        assert hasattr(tp, "get_num_potential_calls")

    def test_prefactor_default(self):
        tp = gpr_optim.StudentTProcessRegression()
        assert tp.get_tp_prefactor() == pytest.approx(1.0)
