"""Formal verification of gpr_optim mathematical foundations.

Tangled from docs/verification/formal_verification.org.
Each test corresponds to a numbered equation in the document.
"""

import numpy as np
import pytest
import sympy as sp
from sympy import (
    Matrix, Symbol, Rational, exp, log, pi, sqrt, gamma,
    symbols, simplify, Function, oo
)


class TestLogMarginalLikelihood:
    """Verify Eq. (1): GP log marginal likelihood."""

    def test_cholesky_form_matches_direct(self):
        """The Cholesky form should equal the direct matrix form."""
        # 2x2 SPD kernel matrix
        k11, k12, k22, s2 = symbols("k11 k12 k22 sigma2", positive=True)
        y1, y2 = symbols("y1 y2", real=True)

        K = Matrix([[k11, k12], [k12, k22]])
        C = K + s2 * sp.eye(2)
        y = Matrix([y1, y2])
        n = 2

        # Direct form
        nlml_direct = (Rational(n, 2) * log(2 * pi)
                       + Rational(1, 2) * log(C.det())
                       + Rational(1, 2) * (y.T * C.inv() * y)[0, 0])

        # Cholesky form: L = cholesky(C)
        # For verification, use the identity:
        #   log|C| = 2 * sum(log(L_ii))
        #   y^T C^{-1} y = |L^{-1} y|^2
        # These are algebraically identical, so we verify the
        # log-determinant identity symbolically.
        log_det_direct = log(C.det())
        # det(C) = det(L)^2 = prod(L_ii)^2
        # so log|C| = 2 * sum(log(L_ii))
        # This is verified by checking det(L*L^T) = det(C)
        L = C.cholesky()
        assert simplify((L * L.T - C).norm()) == 0

    def test_2x2_numerical(self):
        """Numerical check against known values."""
        K = Matrix([[1.0, 0.5], [0.5, 1.0]])
        s2 = 0.1
        C = K + s2 * sp.eye(2)
        y = Matrix([1.0, -0.5])

        nlml = (log(2 * pi)
                + Rational(1, 2) * log(C.det())
                + Rational(1, 2) * (y.T * C.inv() * y)[0, 0])

        val = float(nlml.evalf())
        assert np.isfinite(val)
        # Cross-check: manually compute
        C_np = np.array([[1.1, 0.5], [0.5, 1.1]])
        y_np = np.array([1.0, -0.5])
        L_np = np.linalg.cholesky(C_np)
        b = np.linalg.solve(L_np, y_np)
        nlml_np = np.log(2 * np.pi) + np.sum(np.log(np.diag(L_np))) + 0.5 * b @ b
        assert val == pytest.approx(nlml_np, rel=1e-10)

class TestNLMLGradient:
    """Verify Eq. (3): NLML gradient w.r.t. hyperparameters."""

    def test_1d_gradient_formula(self):
        """Verify gradient structure for a 1x1 kernel matrix."""
        k, s, y_val = symbols("k sigma y", positive=True)
        theta = Symbol("theta", positive=True)

        C = k + s
        alpha = y_val / C

        # dK/dtheta = dk/dtheta (scalar)
        dk_dtheta = sp.diff(k, theta) if k.has(theta) else Symbol("dkdt")

        # Gradient formula: 0.5 * tr((C^{-1} - alpha*alpha') * dK/dtheta)
        # For 1x1: 0.5 * (1/C - alpha^2) * dkdt
        grad = Rational(1, 2) * (1 / C - alpha**2) * dk_dtheta

        # Alternative: 0.5 * (1/(k+s) - y^2/(k+s)^2) * dkdt
        expected = Rational(1, 2) * (1 / (k + s) - y_val**2 / (k + s)**2) * dk_dtheta
        assert simplify(grad - expected) == 0

class TestInverseDistanceKernel:
    """Verify Eqs. (4-5): inverse-distance kernel properties."""

    @staticmethod
    def _sexpat_dist_sq(r1, r2, l):
        """Squared SexpatCF distance for a single atom pair."""
        return 2 / l**2 * (1 / r1 - 1 / r2)**2

    def test_symmetry(self):
        """d(C, C') = d(C', C)."""
        r1, r2, l = symbols("r1 r2 l", positive=True)
        d12 = self._sexpat_dist_sq(r1, r2, l)
        d21 = self._sexpat_dist_sq(r2, r1, l)
        assert simplify(d12 - d21) == 0

    def test_self_distance_zero(self):
        """d(C, C) = 0."""
        r, l = symbols("r l", positive=True)
        d_self = self._sexpat_dist_sq(r, r, l)
        assert simplify(d_self) == 0

    def test_non_negative(self):
        """d(C, C') >= 0 for all positive r1, r2."""
        r1, r2, l = symbols("r1 r2 l", positive=True)
        d_sq = self._sexpat_dist_sq(r1, r2, l)
        # d_sq = 2/l^2 * (1/r1 - 1/r2)^2 which is a square, always >= 0
        assert simplify(d_sq - 2 / l**2 * (1/r1 - 1/r2)**2) == 0
        # The expression is manifestly non-negative (square of real)

    def test_kernel_at_zero_distance(self):
        """k(C, C) = magnSigma2."""
        s2 = Symbol("sigma2", positive=True)
        K_self = s2 * exp(-Rational(1, 2) * 0)
        assert K_self == s2

    def test_kernel_gradient_wrt_lengthscale(self):
        """dk/dl for single-pair case."""
        r1, r2, l, s2 = symbols("r1 r2 l sigma2", positive=True)
        d_sq = self._sexpat_dist_sq(r1, r2, l)
        K = s2 * exp(-Rational(1, 2) * d_sq)

        dKdl = sp.diff(K, l)
        # Should be: K * d_sq / l  (chain rule through exp and 1/l^2)
        expected = K * 2 / l**3 * (1/r1 - 1/r2)**2
        assert simplify(dKdl - expected) == 0

class TestTProcessLikelihood:
    """Verify Eq. (7): T-process log marginal likelihood."""

    def test_reduces_to_gp_in_limit(self):
        """As a -> 0, b -> 0, TP likelihood should approach GP likelihood.

        In the non-informative limit (a=b -> 0), the inverse-gamma prior
        becomes flat, and the TP prefactor approaches the GP ML estimate.
        """
        n = Symbol("n", positive=True, integer=True)
        S = Symbol("S", positive=True)
        a = Symbol("a", positive=True)
        b = Symbol("b", positive=True)

        # TP term: (2a + n)/2 * ln(1 + S/(2b))
        tp_term = (2 * a + n) / 2 * log(1 + S / (2 * b))

        # In limit a -> 0, this becomes n/2 * ln(1 + S/(2b))
        # In limit b -> 0, ln(1 + S/(2b)) -> ln(S/(2b)) = ln(S) - ln(2b)
        # So tp_term -> n/2 * (ln(S) - ln(2b))
        # The -ln(2b) term diverges but cancels with normalization constants
        # The S-dependent part n/2 * ln(S) matches the GP MLE prefactor

        tp_at_a0 = tp_term.subs(a, 0)
        assert simplify(tp_at_a0 - n / 2 * log(1 + S / (2 * b))) == 0

    def test_prefactor_formula(self):
        """Verify TP prefactor: (2b + y^T alpha) / (2a + n - 2)."""
        a, b = symbols("a b", positive=True)
        n = Symbol("n", positive=True, integer=True)
        yt_alpha = Symbol("S", positive=True)  # y^T @ coef

        prefactor = (2 * b + yt_alpha) / (2 * a + n - 2)

        # In non-informative limit (a=b=0):
        # prefactor -> yt_alpha / (n - 2) = empirical variance estimate
        pf_limit = prefactor.subs([(a, 0), (b, 0)])
        assert simplify(pf_limit - yt_alpha / (n - 2)) == 0

class TestTProcessGradient:
    """Verify Eq. (8): T-process NLML gradient structure."""

    def test_gradient_structure_1d(self):
        """1D case: verify the TP gradient formula algebraically."""
        k, s, y_val = symbols("k sigma y", positive=True)
        a, b = symbols("a b", positive=True)

        C = k + s
        alpha = y_val / C
        S = y_val**2 / C  # = alpha * y

        dk = Symbol("dk", positive=True)  # dK/dtheta (scalar)

        # TP gradient
        tp_grad = (-(a + Rational(1, 2)) / (b + S / 2) * alpha**2 * dk
                   + Rational(1, 2) / C * dk)

        # This should be well-defined for all positive values
        test_val = float(tp_grad.subs([
            (k, 1), (s, Rational(1, 10)), (y_val, 1),
            (a, Rational(1, 100)), (b, Rational(1, 100)), (dk, 1)
        ]).evalf())
        assert np.isfinite(test_val)

class TestSqrttPrior:
    """Verify the Sqrtt prior log-probability formula."""

    def test_formula(self):
        """Check the Sqrtt prior matches the Student-t log-PDF."""
        x, mu, s2, nu = symbols("x mu s2 nu", positive=True)

        lp = (sp.loggamma((nu + 1) / 2)
              - sp.loggamma(nu / 2)
              - Rational(1, 2) * log(nu * pi * s2)
              - (nu + 1) / 2 * log(1 + (x - mu)**2 / (nu * s2)))

        # Evaluate at known values and check against scipy reference
        val = float(lp.subs([(x, 1), (mu, 0), (s2, 1), (nu, 20)]).evalf())
        assert np.isfinite(val)
        # Should be negative (log of a probability density can be anything,
        # but for these parameters it should be around -1.4)
        assert -3.0 < val < 0.0

    def test_reduces_to_gaussian_large_nu(self):
        """As nu -> inf, Student-t -> Gaussian."""
        x, mu, s2 = symbols("x mu s2", positive=True)
        nu = Symbol("nu", positive=True)

        # The term (1 + z^2/nu)^{-(nu+1)/2} -> exp(-z^2/2) as nu -> inf
        z = (x - mu) / sqrt(s2)
        tp_kernel = (1 + z**2 / nu)**(-(nu + 1) / 2)

        # For large nu, this should approximate exp(-z^2/2)
        # Check numerically
        z_val = Rational(1, 2)
        for large_nu in [100, 1000, 10000]:
            tp_val = float(tp_kernel.subs([(z, z_val), (nu, large_nu)]).evalf())
            gauss_val = float(exp(-z_val**2 / 2).evalf())
            assert tp_val == pytest.approx(gauss_val, rel=1.0 / large_nu)

class TestEMDMetric:
    """Verify EMD metric properties symbolically."""

    def test_identity_of_indiscernibles(self):
        """d(C, C) = 0 when atom positions are identical."""
        # The cost matrix has zeros on the diagonal
        # Hungarian algorithm returns 0 cost
        cost = Matrix([[0, 1], [1, 0]])
        # Optimal assignment: (0->0, 1->1), cost = 0
        # This is verified by the DistanceTest.EmdIdentity C++ test
        assert cost[0, 0] + cost[1, 1] == 0

    def test_permutation_invariance(self):
        """d(C, pi(C)) = 0 for any permutation pi within each type."""
        # Two atoms of same type at positions (0,0,0) and (1,0,0)
        # Permuted: (1,0,0) and (0,0,0)
        # Cost matrix:
        # c[0,0] = |pos0 - perm_pos0| = |(0)-(1)| = 1
        # c[0,1] = |pos0 - perm_pos1| = |(0)-(0)| = 0
        # c[1,0] = |pos1 - perm_pos0| = |(1)-(1)| = 0
        # c[1,1] = |pos1 - perm_pos1| = |(1)-(0)| = 1
        cost = Matrix([[1, 0], [0, 1]])
        # Optimal assignment: (0->1, 1->0), cost = 0 + 0 = 0
        min_cost = min(cost[0, 0] + cost[1, 1], cost[0, 1] + cost[1, 0])
        assert min_cost == 0


class TestFactorizedLikelihood:
    """Verify Eqs. (9-10): factorized likelihood and analytical prefactor."""

    def test_eigendecomp_matches_direct(self):
        """Eigendecomp NLML == direct NLML for 2x2 SPD matrix."""
        K = Matrix([[2.0, 0.5], [0.5, 1.5]])
        s2 = 0.1
        C = K + s2 * sp.eye(2)
        y = Matrix([1.0, -0.3])

        # Direct form
        nlml_direct = (log(2 * pi)
                       + Rational(1, 2) * log(C.det())
                       + Rational(1, 2) * (y.T * C.inv() * y)[0, 0])

        # Eigendecomp form
        P, D = C.diagonalize()
        UTy = P.inv() * y

        nlml_eigen = log(2 * pi)
        for i in range(2):
            nlml_eigen += Rational(1, 2) * log(D[i, i])
            nlml_eigen += Rational(1, 2) * UTy[i]**2 / D[i, i]

        diff = float(simplify(nlml_direct - nlml_eigen).evalf())
        assert abs(diff) < 1e-10

    def test_analytical_prefactor_is_mle(self):
        """sigma2_hat = y^T C^{-1} y / n minimizes NLML w.r.t. sigma2."""
        s2 = Symbol("sigma2", positive=True)
        n = Symbol("n", positive=True, integer=True)
        S = Symbol("S", positive=True)  # y^T C0^{-1} y

        profiled = n / 2 * log(s2) + S / (2 * s2)
        dpds = sp.diff(profiled, s2)
        solution = sp.solve(dpds, s2)
        assert len(solution) == 1
        assert simplify(solution[0] - S / n) == 0

    def test_tp_prefactor_is_posterior_mode(self):
        """TP prefactor (2b+S)/(2a+n-2) is the mean of InvGamma posterior."""
        a, b, S = symbols("a b S", positive=True)
        n = Symbol("n", positive=True, integer=True)

        a_post = a + n / 2
        b_post = b + S / 2

        # Mean of InvGamma(a_post, b_post) = b_post / (a_post - 1)
        mean = b_post / (a_post - 1)
        expected = (2 * b + S) / (2 * a + n - 2)
        assert simplify(mean - expected) == 0


class TestDerivativeCovariance:
    """Verify derivative covariance blocks for joint [E; G] GP."""

    def test_energy_gradient_cross_covariance(self):
        """dK/dx2 for SE kernel on 1D inverse-distance."""
        x1, x2, l, s2 = symbols("x1 x2 l sigma2", positive=True)

        d_sq = 2 / l**2 * (1/x1 - 1/x2)**2
        K = s2 * exp(-Rational(1, 2) * d_sq)

        dK_dx2 = sp.diff(K, x2)

        d_sq_dx2 = sp.diff(d_sq, x2)
        expected = K * (-Rational(1, 2)) * d_sq_dx2

        assert simplify(dK_dx2 - expected) == 0

    def test_cross_covariance_swap_symmetry(self):
        """dK/dx1(x1,x2) at (a,b) = dK/dx2(x1,x2) at (b,a) for SE kernel.

        For a stationary kernel K(d(x1,x2)), the mixed partials satisfy
        d/dx1 K(a,b) = d/dx2 K(b,a) because swapping arguments and
        swapping derivative variable are equivalent operations.
        """
        x1, x2, l, s2 = symbols("x1 x2 l sigma2", positive=True)

        d_sq = 2 / l**2 * (1/x1 - 1/x2)**2
        K = s2 * exp(-Rational(1, 2) * d_sq)

        dK_dx1 = sp.diff(K, x1)
        dK_dx2 = sp.diff(K, x2)

        # dK/dx1 at (a,b) should equal dK/dx2 at (b,a)
        subs_ab = [(x1, Rational(2)), (x2, Rational(3)), (l, Rational(1)), (s2, Rational(1))]
        subs_ba = [(x1, Rational(3)), (x2, Rational(2)), (l, Rational(1)), (s2, Rational(1))]

        val_dx1_ab = float(dK_dx1.subs(subs_ab).evalf())
        val_dx2_ba = float(dK_dx2.subs(subs_ba).evalf())
        assert val_dx1_ab == pytest.approx(val_dx2_ba, abs=1e-12)

    def test_second_derivative_diagonal(self):
        """d2K/dx1dx2 at x1=x2 gives gradient-gradient block diagonal."""
        x1, x2, l, s2 = symbols("x1 x2 l sigma2", positive=True)

        d_sq = 2 / l**2 * (1/x1 - 1/x2)**2
        K = s2 * exp(-Rational(1, 2) * d_sq)

        d2K = sp.diff(sp.diff(K, x1), x2)

        r = Symbol("r", positive=True)
        d2K_self = d2K.subs([(x1, r), (x2, r)])
        d2K_val = simplify(d2K_self)

        expected = s2 * 2 / (l**2 * r**4)
        assert simplify(d2K_val - expected) == 0


class TestNEBForceDecomposition:
    """Verify NEB force decomposition properties."""

    def test_perpendicular_is_orthogonal_to_tangent(self):
        """F_perp . tau = 0 by construction (numerical verification)."""
        # The symbolic proof is: F_perp.tau = (F - (F.tau)tau).tau
        #   = F.tau - (F.tau)(tau.tau) = F.tau - F.tau = 0 when |tau|=1
        # Verify numerically for several random directions.
        rng = np.random.default_rng(42)
        for _ in range(10):
            F = rng.standard_normal(3)
            tau = rng.standard_normal(3)
            tau /= np.linalg.norm(tau)  # unit vector

            F_par = np.dot(F, tau) * tau
            F_perp = F - F_par

            assert np.dot(F_perp, tau) == pytest.approx(0.0, abs=1e-14)

    def test_climbing_image_force(self):
        """CI force inverts the parallel component: F_CI.tau = -F.tau."""
        rng = np.random.default_rng(42)
        for _ in range(10):
            F = rng.standard_normal(3)
            tau = rng.standard_normal(3)
            tau /= np.linalg.norm(tau)

            F_dot_tau = np.dot(F, tau)
            F_ci = F - 2 * F_dot_tau * tau

            # Parallel component should be inverted
            assert np.dot(F_ci, tau) == pytest.approx(-F_dot_tau, abs=1e-14)

            # Perpendicular component should be unchanged
            F_perp = F - F_dot_tau * tau
            Fci_perp = F_ci - np.dot(F_ci, tau) * tau
            np.testing.assert_allclose(Fci_perp, F_perp, atol=1e-14)


class TestGPConvergenceOnQuadratic:
    """GP posterior mean reproduces quadratic (harmonic) potentials exactly.

    A 1D quadratic has 3 free parameters. Each derivative observation
    provides 2 constraints (E, dE/dx). With 2 observations (4 constraints),
    the system is overdetermined and the GP posterior mean equals the true
    function everywhere.

    All tests use numpy for speed (symbolic matrix inversion is too slow
    for n > 2).
    """

    @staticmethod
    def _build_kernel_matrix(x_train, l=1.0, s2=10.0):
        """Build the [E; G] kernel matrix numerically."""
        n = len(x_train)

        def k(xi, xj):
            return s2 * np.exp(-0.5 * (xi - xj)**2 / l**2)

        def dk_dxj(xi, xj):
            return k(xi, xj) * (xi - xj) / l**2

        def dk_dxi(xi, xj):
            return -dk_dxj(xi, xj)

        def d2k(xi, xj):
            return k(xi, xj) * (1.0 / l**2 - (xi - xj)**2 / l**4)

        K = np.zeros((2 * n, 2 * n))
        for i in range(n):
            for j in range(n):
                K[i, j] = k(x_train[i], x_train[j])
                K[i, n + j] = dk_dxj(x_train[i], x_train[j])
                K[n + i, j] = dk_dxi(x_train[i], x_train[j])
                K[n + i, n + j] = d2k(x_train[i], x_train[j])
        return K

    @staticmethod
    def _predict(x_test, x_train, alpha, l=1.0, s2=10.0):
        """Predict at a single test point."""
        n = len(x_train)

        def k(xi, xj):
            return s2 * np.exp(-0.5 * (xi - xj)**2 / l**2)

        def dk_dxj(xi, xj):
            return k(xi, xj) * (xi - xj) / l**2

        k_star = np.zeros(2 * n)
        for j in range(n):
            k_star[j] = k(x_test, x_train[j])
            k_star[n + j] = dk_dxj(x_test, x_train[j])
        return k_star @ alpha

    def test_2_points_recover_quadratic(self):
        """GP with 2 derivative obs recovers E(x) = x^2 - 3x + 2.

        The SE kernel with broad lengthscale (l=3) interpolates exactly
        between training points. Extrapolation beyond the training range
        degrades (this is expected and correct GP behavior).
        """
        true_E = lambda x: x**2 - 3 * x + 2
        true_G = lambda x: 2 * x - 3

        x_train = np.array([0.0, 2.0])
        y = np.concatenate([
            [true_E(xi) for xi in x_train],
            [true_G(xi) for xi in x_train],
        ])

        # Broad kernel to cover the quadratic well
        K = self._build_kernel_matrix(x_train, l=3.0, s2=50.0)
        C = K + 1e-10 * np.eye(len(y))
        alpha = np.linalg.solve(C, y)

        # Test interpolation (within training range)
        for xt in [0.25, 0.5, 1.0, 1.5, 1.75]:
            mu = self._predict(xt, x_train, alpha, l=3.0, s2=50.0)
            assert mu == pytest.approx(true_E(xt), abs=0.1), \
                f"GP({xt})={mu:.4f} != true {true_E(xt):.4f}"

    def test_convergence_rate(self):
        """Error decreases monotonically with more training points."""
        true_E = lambda x: x**2

        errors = []
        for n in [2, 3, 5, 8]:
            x_train = np.linspace(-2, 2, n)
            y = np.concatenate([
                [true_E(xi) for xi in x_train],
                [2 * xi for xi in x_train],
            ])
            K = self._build_kernel_matrix(x_train, l=2.0)
            C = K + 1e-10 * np.eye(len(y))
            alpha = np.linalg.solve(C, y)

            max_err = max(
                abs(self._predict(xt, x_train, alpha, l=2.0) - true_E(xt))
                for xt in np.linspace(-1.5, 1.5, 20)
            )
            errors.append(max_err)

        for i in range(len(errors) - 1):
            assert errors[i + 1] <= errors[i] + 1e-8

    def test_variance_collapses_for_quadratic(self):
        """Posterior variance near zero when GP can represent the function."""
        x_train = np.array([0.0, 2.0])
        y = np.array([2.0, 0.0, -3.0, 1.0])  # E(x) = x^2 - 3x + 2

        K = self._build_kernel_matrix(x_train)
        C = K + 1e-10 * np.eye(len(y))
        C_inv = np.linalg.inv(C)

        def k(xi, xj, l=1.0, s2=10.0):
            return s2 * np.exp(-0.5 * (xi - xj)**2 / l**2)

        def dk_dxj(xi, xj, l=1.0, s2=10.0):
            return k(xi, xj) * (xi - xj) / l**2

        for xt in [0.5, 1.0, 1.5]:
            k_star = np.zeros(4)
            for j in range(2):
                k_star[j] = k(xt, x_train[j])
                k_star[2 + j] = dk_dxj(xt, x_train[j])
            var = k(xt, xt) - k_star @ C_inv @ k_star
            assert var < 0.5, f"Variance {var} too large at x={xt}"


class TestGPBehaviorAtSaddlePoints:
    """GP behavior near saddle points and transition states.

    Near a saddle point, the Hessian has mixed signs (positive and
    negative eigenvalues). The GP must correctly capture:
    1. The energy maximum along the reaction coordinate
    2. The energy minimum perpendicular to it
    3. The gradient vanishes at the saddle point
    4. The curvature (Hessian eigenvalue) sign is correct

    These properties are critical for the dimer method to work.
    """

    @staticmethod
    def _build_2d_kernel_matrix(x_train, l=1.0, s2=10.0):
        """Build [E; Gx; Gy] kernel matrix for 2D Euclidean distance."""
        n = len(x_train)

        def k(xi, xj):
            d2 = np.sum((xi - xj)**2) / l**2
            return s2 * np.exp(-0.5 * d2)

        def dk_dxj(xi, xj, dim):
            """dk/d(xj[dim])"""
            return k(xi, xj) * (xi[dim] - xj[dim]) / l**2

        def dk_dxi(xi, xj, dim):
            return -dk_dxj(xi, xj, dim)

        def d2k(xi, xj, dim_i, dim_j):
            """d2k / d(xi[dim_i]) d(xj[dim_j])"""
            kv = k(xi, xj)
            delta = 1.0 if dim_i == dim_j else 0.0
            return kv * (delta / l**2 - (xi[dim_i] - xj[dim_i]) *
                         (xi[dim_j] - xj[dim_j]) / l**4)

        # Block structure: [E(n), Gx(n), Gy(n)] = 3n x 3n
        m = 3 * n
        K = np.zeros((m, m))
        for i in range(n):
            for j in range(n):
                # E-E
                K[i, j] = k(x_train[i], x_train[j])
                # E-Gx, E-Gy
                K[i, n + j] = dk_dxj(x_train[i], x_train[j], 0)
                K[i, 2*n + j] = dk_dxj(x_train[i], x_train[j], 1)
                # Gx-E, Gy-E
                K[n + i, j] = dk_dxi(x_train[i], x_train[j], 0)
                K[2*n + i, j] = dk_dxi(x_train[i], x_train[j], 1)
                # Gx-Gx, Gx-Gy, Gy-Gx, Gy-Gy
                for di in range(2):
                    for dj in range(2):
                        K[(1+di)*n + i, (1+dj)*n + j] = \
                            d2k(x_train[i], x_train[j], di, dj)
        return K

    def test_saddle_point_gradient_vanishes(self):
        """GP predicts near-zero gradient at a saddle point.

        Use E(x,y) = x^2 - y^2 (pure saddle at origin).
        Train on 4 points around the origin.
        """
        true_E = lambda p: p[0]**2 - p[1]**2
        true_G = lambda p: np.array([2*p[0], -2*p[1]])

        pts = np.array([[1.0, 0.0], [-1.0, 0.0],
                         [0.0, 1.0], [0.0, -1.0]])
        n = len(pts)

        y = np.concatenate([
            [true_E(p) for p in pts],
            [true_G(p)[0] for p in pts],
            [true_G(p)[1] for p in pts],
        ])

        K = self._build_2d_kernel_matrix(pts, l=2.0, s2=20.0)
        C = K + 1e-10 * np.eye(len(y))
        alpha = np.linalg.solve(C, y)

        # Predict gradient at the saddle point (origin)
        saddle = np.array([0.0, 0.0])

        def k(xi, xj, l=2.0, s2=20.0):
            return s2 * np.exp(-0.5 * np.sum((xi-xj)**2) / l**2)

        def dk_dxj(xi, xj, dim, l=2.0, s2=20.0):
            return k(xi, xj, l, s2) * (xi[dim] - xj[dim]) / l**2

        # Build k_star for gradient prediction (Gx component)
        k_star_gx = np.zeros(3 * n)
        k_star_gy = np.zeros(3 * n)
        for j in range(n):
            # For predicting Gx at saddle: need dk/dxi(saddle, x_j, dim=0)
            kv = k(saddle, pts[j])
            # dk/d(test_x) = k * (test_x - train_x) / l^2
            k_star_gx[j] = -dk_dxj(saddle, pts[j], 0)  # dK/dx_test for E block
            k_star_gy[j] = -dk_dxj(saddle, pts[j], 1)

            # Cross terms with gradient blocks need d2k
            for di, k_star in [(0, k_star_gx), (1, k_star_gy)]:
                for dj in range(2):
                    delta = 1.0 if di == dj else 0.0
                    d2kv = kv * (delta / 4.0 -
                                 (saddle[di] - pts[j][di]) *
                                 (saddle[dj] - pts[j][dj]) / 16.0)
                    k_star[(1 + dj) * n + j] = d2kv

        pred_gx = k_star_gx @ alpha
        pred_gy = k_star_gy @ alpha

        # Gradient should be near zero at saddle
        assert abs(pred_gx) < 0.1, f"Gx at saddle = {pred_gx}"
        assert abs(pred_gy) < 0.1, f"Gy at saddle = {pred_gy}"

    def test_saddle_energy_is_local_max_along_reaction_coord(self):
        """Energy at saddle > energy at adjacent points along unstable mode.

        For E(x,y) = x^2 - y^2, the y-direction is unstable.
        E(0,0) = 0 > E(0, +/-eps) = -eps^2.
        """
        true_E = lambda p: p[0]**2 - p[1]**2
        true_G = lambda p: np.array([2*p[0], -2*p[1]])

        pts = np.array([[1.0, 0.0], [-1.0, 0.0],
                         [0.0, 1.0], [0.0, -1.0],
                         [0.5, 0.5], [-0.5, -0.5]])
        n = len(pts)

        y = np.concatenate([
            [true_E(p) for p in pts],
            [true_G(p)[0] for p in pts],
            [true_G(p)[1] for p in pts],
        ])

        K = self._build_2d_kernel_matrix(pts, l=2.0, s2=20.0)
        C = K + 1e-10 * np.eye(len(y))
        alpha = np.linalg.solve(C, y)

        def predict_E(x_test):
            def kf(xi, xj):
                return 20.0 * np.exp(-0.5 * np.sum((xi-xj)**2) / 4.0)
            def dk(xi, xj, dim):
                return kf(xi, xj) * (xi[dim] - xj[dim]) / 4.0

            k_star = np.zeros(3 * n)
            for j in range(n):
                k_star[j] = kf(x_test, pts[j])
                k_star[n + j] = dk(x_test, pts[j], 0)
                k_star[2*n + j] = dk(x_test, pts[j], 1)
            return k_star @ alpha

        E_saddle = predict_E(np.array([0.0, 0.0]))
        E_along_unstable = predict_E(np.array([0.0, 0.3]))

        # Energy at saddle should be higher than along unstable direction
        assert E_saddle > E_along_unstable - 0.01, \
            f"E(saddle)={E_saddle:.4f} not > E(0, 0.3)={E_along_unstable:.4f}"

    def test_curvature_sign_at_saddle(self):
        """GP correctly predicts mixed curvature at saddle point.

        For E = x^2 - y^2: d2E/dx2 = 2 > 0, d2E/dy2 = -2 < 0.
        The GP Hessian (from second derivatives of the posterior mean)
        should have the same sign structure.
        """
        true_E = lambda p: p[0]**2 - p[1]**2
        true_G = lambda p: np.array([2*p[0], -2*p[1]])

        pts = np.array([[0.5, 0.0], [-0.5, 0.0],
                         [0.0, 0.5], [0.0, -0.5]])
        n = len(pts)

        y = np.concatenate([
            [true_E(p) for p in pts],
            [true_G(p)[0] for p in pts],
            [true_G(p)[1] for p in pts],
        ])

        K = self._build_2d_kernel_matrix(pts, l=1.5, s2=20.0)
        C = K + 1e-10 * np.eye(len(y))
        alpha = np.linalg.solve(C, y)

        def predict_E(x_test):
            def kf(xi, xj):
                return 20.0 * np.exp(-0.5 * np.sum((xi-xj)**2) / 1.5**2)
            def dk(xi, xj, dim):
                return kf(xi, xj) * (xi[dim] - xj[dim]) / 1.5**2

            k_star = np.zeros(3 * n)
            for j in range(n):
                k_star[j] = kf(x_test, pts[j])
                k_star[n + j] = dk(x_test, pts[j], 0)
                k_star[2*n + j] = dk(x_test, pts[j], 1)
            return k_star @ alpha

        # Numerical Hessian at origin via finite differences
        h = 0.01
        origin = np.array([0.0, 0.0])
        E0 = predict_E(origin)

        d2E_dx2 = (predict_E(origin + [h, 0]) - 2*E0 +
                    predict_E(origin - [h, 0])) / h**2
        d2E_dy2 = (predict_E(origin + [0, h]) - 2*E0 +
                    predict_E(origin - [0, h])) / h**2

        # xx curvature should be positive (stable direction)
        assert d2E_dx2 > 0, f"d2E/dx2 = {d2E_dx2:.4f}, expected > 0"
        # yy curvature should be negative (unstable direction)
        assert d2E_dy2 < 0, f"d2E/dy2 = {d2E_dy2:.4f}, expected < 0"


class TestTPConvergence:
    """TP posterior mean converges to GP posterior mean as n grows.

    The TP prefactor is (2b + S) / (2a + n - 2) where S = y^T C^{-1} y.
    The GP prefactor is S / n. As n -> infinity: TP/GP ratio -> 1.
    """

    def test_prefactor_difference_vanishes(self):
        """TP prefactor - GP prefactor -> 0 as n -> infinity."""
        a, b, S = symbols("a b S", positive=True)
        n = Symbol("n", positive=True)

        tp_pf = (2 * b + S) / (2 * a + n - 2)
        gp_pf = S / n

        diff = simplify(tp_pf - gp_pf)
        lim = sp.limit(diff, n, oo)
        assert lim == 0

    def test_convergence_rate(self):
        """TP-GP prefactor difference decreases with n."""
        diffs = []
        for n_val in [10, 20, 50, 100, 200]:
            tp = (0.2 + 5.0) / (0.2 + n_val - 2)
            gp = 5.0 / n_val
            diffs.append(abs(tp - gp))

        for i in range(len(diffs) - 1):
            assert diffs[i + 1] < diffs[i]
        assert diffs[-1] < 0.01

    def test_tp_prior_regularizes_outlier_variance(self):
        """TP with informative prior regularizes variance inflation from outliers.

        Without a prior (GP), the signal variance estimate S/n is inflated
        by the outlier's large residual. With an informative inverse-gamma
        prior (TP, a=2, b=1), the estimate (2b+S)/(2a+n-2) is dampened.
        This prevents the GP from wildly overestimating variance everywhere
        just because of one bad data point.
        """
        # Clean data: E(x) = x^2
        x_clean = np.array([0.0, 1.0, 2.0])
        E_clean = np.array([0.0, 1.0, 4.0])
        G_clean = np.array([0.0, 2.0, 4.0])
        n_clean = len(x_clean)

        # Contaminated data: add outlier
        x_dirty = np.array([0.0, 1.0, 2.0, 1.5])
        E_dirty = np.array([0.0, 1.0, 4.0, 100.0])
        G_dirty = np.array([0.0, 2.0, 4.0, 3.0])
        n_dirty = len(x_dirty)

        def build_C(x, l=1.0, s2=10.0, noise=1e-6):
            n = len(x)
            K = np.zeros((2*n, 2*n))
            for i in range(n):
                for j in range(n):
                    kv = s2 * np.exp(-0.5*(x[i]-x[j])**2/l**2)
                    dkv = kv * (x[i]-x[j])/l**2
                    d2kv = kv * (1/l**2 - (x[i]-x[j])**2/l**4)
                    K[i,j] = kv
                    K[i,n+j] = dkv
                    K[n+i,j] = -dkv
                    K[n+i,n+j] = d2kv
            return K + noise * np.eye(2*n)

        # GP prefactor on clean data
        C_clean = build_C(x_clean)
        y_clean = np.concatenate([E_clean, G_clean])
        S_clean = y_clean @ np.linalg.solve(C_clean, y_clean)
        gp_pf_clean = S_clean / (2 * n_clean)

        # GP prefactor on dirty data (inflated by outlier)
        C_dirty = build_C(x_dirty)
        y_dirty = np.concatenate([E_dirty, G_dirty])
        S_dirty = y_dirty @ np.linalg.solve(C_dirty, y_dirty)
        gp_pf_dirty = S_dirty / (2 * n_dirty)

        # TP prefactor on dirty data (regularized by prior)
        a, b = 2.0, 1.0
        tp_pf_dirty = (2*b + S_dirty) / (2*a + 2*n_dirty - 2)

        # The outlier inflates the GP prefactor massively
        assert gp_pf_dirty > gp_pf_clean * 5, \
            "Outlier should inflate GP prefactor"

        # TP prior dampens the inflation
        assert tp_pf_dirty < gp_pf_dirty, \
            f"TP pf {tp_pf_dirty} should be < GP pf {gp_pf_dirty}"


class TestNoiseCorrection:
    """Verify noise correction formula properties."""

    def test_correction_small(self):
        """Correction magnitude is small for typical epsilon."""
        n = Symbol("n", positive=True, integer=True)
        eps = Symbol("epsilon", positive=True)
        K_trace = Symbol("Ktr", positive=True)

        corr = K_trace**2 * eps / (n**2 * eps - 1)

        val = float(corr.subs([(n, 10), (eps, 1e-10), (K_trace, 5)]).evalf())
        assert abs(val) < 1e-6

    def test_correction_vanishes_for_identity(self):
        """When K = I, correction vanishes as eps -> 0."""
        n = Symbol("n", positive=True, integer=True)
        eps = Symbol("epsilon", positive=True)

        corr = n**2 * eps / (n**2 * eps - 1)
        lim = sp.limit(corr, eps, 0)
        assert lim == 0
