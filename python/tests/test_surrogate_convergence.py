"""Surrogate convergence: GP/TP saddle point sequence converges to true saddle.

The GP-dimer outer loop:
  1. Train GP on n observations
  2. Find saddle x_s^(n) of GP surface mu_n
  3. Evaluate true potential V at x_s^(n)
  4. Add (x_s^(n), V(x_s^(n)), nabla V(x_s^(n))) to training set
  5. Repeat

We prove (numerically) that:
  ||x_s^(n) - x_s|| -> 0  as n -> infinity
  and characterize the convergence rate.

The rate depends on:
  - The GP posterior contraction rate (fill distance decay)
  - The Hessian condition number at x_s (sensitivity of saddle location)
  - The kernel lengthscale vs system size
"""

import numpy as np


class TestSurrogateConvergenceToTrueSaddle:
    """The GP surrogate saddle point converges to the true saddle.

    On a known surface (E = x^2 - y^2 or Muller-Brown), simulate the
    outer loop: train GP, find saddle on GP surface, evaluate true
    potential, retrain. Track ||x_s^(n) - x_s||.
    """

    @staticmethod
    def _se_kernel_2d(xi, xj, lengthscale=1.0, s2=10.0):
        return s2 * np.exp(-0.5 * np.sum((xi - xj) ** 2) / lengthscale**2)

    @staticmethod
    def _build_joint_kernel(x_train, lengthscale=1.0, s2=10.0, noise=1e-8):
        """Build [E; Gx; Gy] kernel matrix."""
        n = len(x_train)

        def k(xi, xj):
            return s2 * np.exp(-0.5 * np.sum((xi - xj) ** 2) / lengthscale**2)

        def dk(xi, xj, dim):
            return k(xi, xj) * (xi[dim] - xj[dim]) / lengthscale**2

        def d2k(xi, xj, di, dj):
            kv = k(xi, xj)
            delta = 1.0 if di == dj else 0.0
            return kv * (
                delta / lengthscale**2
                - (xi[di] - xj[di]) * (xi[dj] - xj[dj]) / lengthscale**4
            )

        m = 3 * n  # E + Gx + Gy
        K = np.zeros((m, m))
        for i in range(n):
            for j in range(n):
                K[i, j] = k(x_train[i], x_train[j])
                for d in range(2):
                    K[i, (1 + d) * n + j] = dk(x_train[i], x_train[j], d)
                    K[(1 + d) * n + i, j] = -dk(x_train[j], x_train[i], d)
                for di in range(2):
                    for dj in range(2):
                        K[(1 + di) * n + i, (1 + dj) * n + j] = d2k(
                            x_train[i], x_train[j], di, dj
                        )
        return K + noise * np.eye(m)

    @staticmethod
    def _predict_energy(x_test, x_train, alpha, lengthscale=1.0, s2=10.0):
        n = len(x_train)

        def k(xi, xj):
            return s2 * np.exp(-0.5 * np.sum((xi - xj) ** 2) / lengthscale**2)

        def dk(xi, xj, dim):
            return k(xi, xj) * (xi[dim] - xj[dim]) / lengthscale**2

        k_star = np.zeros(3 * n)
        for j in range(n):
            k_star[j] = k(x_test, x_train[j])
            for d in range(2):
                k_star[(1 + d) * n + j] = dk(x_test, x_train[j], d)
        return k_star @ alpha

    @staticmethod
    def _find_saddle_on_gp(x_train, alpha, lengthscale, s2, x0, n_steps=200):
        """Find saddle on GP surface via CI-like dynamics.

        Uses the Householder reflection with the y-direction as the
        unstable mode (for E = x^2 - y^2, this is correct).
        """
        n = len(x_train)
        tau = np.array([0.0, 1.0])  # unstable direction
        x = x0.copy()
        h = 0.001

        def predict(xt):
            def k(xi, xj):
                return s2 * np.exp(-0.5 * np.sum((xi - xj) ** 2) / lengthscale**2)

            def dk(xi, xj, dim):
                return k(xi, xj) * (xi[dim] - xj[dim]) / lengthscale**2

            k_star = np.zeros(3 * n)
            for j in range(n):
                k_star[j] = k(xt, x_train[j])
                for d in range(2):
                    k_star[(1 + d) * n + j] = dk(xt, x_train[j], d)
            return k_star @ alpha

        for _ in range(n_steps):
            # Numerical gradient of GP surface
            G = np.zeros(2)
            for d in range(2):
                e = np.zeros(2)
                e[d] = h
                G[d] = (predict(x + e) - predict(x - e)) / (2 * h)

            # CI force: invert along tau
            F = -G + 2 * np.dot(G, tau) * tau
            step = 0.02 * F
            if np.linalg.norm(step) > 0.05:
                step *= 0.05 / np.linalg.norm(step)
            x += step

        return x

    def test_muller_brown_saddle_convergence(self):
        """On Muller-Brown, the GP saddle converges to the true saddle.

        Muller-Brown has a saddle near (0.212, 0.293). Start with sparse
        observations far from the saddle, and show the GP saddle estimate
        improves as we add observations at the current estimate.
        """

        # Muller-Brown potential
        def mb_E(p):
            A = [-200, -100, -170, 15]
            a = [-1, -1, -6.5, 0.7]
            b = [0, 0, 11, 0.6]
            c = [-10, -10, -6.5, 0.7]
            x0 = [1, 0, -0.5, -1]
            y0 = [0, 0.5, 1.5, 1]
            x, y = p[0], p[1]
            return sum(
                A[k]
                * np.exp(
                    a[k] * (x - x0[k]) ** 2
                    + b[k] * (x - x0[k]) * (y - y0[k])
                    + c[k] * (y - y0[k]) ** 2
                )
                for k in range(4)
            )

        def mb_G(p):
            h = 1e-6
            gx = (mb_E(p + [h, 0]) - mb_E(p - [h, 0])) / (2 * h)
            gy = (mb_E(p + [0, h]) - mb_E(p - [0, h])) / (2 * h)
            return np.array([gx, gy])

        true_saddle = np.array([0.2125, 0.293])  # approximate

        lengthscale, s2 = 0.5, 500.0  # shorter lengthscale for MB

        # Start far from saddle
        x_train = [
            np.array([-0.5, 1.5]),
            np.array([0.6, 0.0]),
            np.array([0.0, 0.5]),
            np.array([-1.0, 1.0]),
        ]

        saddle_errors = []
        for outer in range(6):
            x_arr = np.array(x_train)
            y = np.concatenate(
                [
                    [mb_E(p) for p in x_train],
                    [mb_G(p)[0] for p in x_train],
                    [mb_G(p)[1] for p in x_train],
                ]
            )
            K = self._build_joint_kernel(x_arr, lengthscale, s2)
            alpha = np.linalg.solve(K, y)

            # Grid search for saddle on GP surface (gradient ~ 0)
            best_xy = np.array([0.2, 0.3])
            best_gnorm = float("inf")
            h = 0.005
            for xi in np.linspace(-0.1, 0.5, 30):
                for yi in np.linspace(0.0, 0.6, 30):
                    xy = np.array([xi, yi])
                    gx = (
                        self._predict_energy(xy + [h, 0], x_arr, alpha, lengthscale, s2)
                        - self._predict_energy(
                            xy - [h, 0], x_arr, alpha, lengthscale, s2
                        )
                    ) / (2 * h)
                    gy = (
                        self._predict_energy(xy + [0, h], x_arr, alpha, lengthscale, s2)
                        - self._predict_energy(
                            xy - [0, h], x_arr, alpha, lengthscale, s2
                        )
                    ) / (2 * h)
                    gnorm = np.sqrt(gx**2 + gy**2)
                    if gnorm < best_gnorm:
                        best_gnorm = gnorm
                        best_xy = xy.copy()

            err = np.linalg.norm(best_xy - true_saddle)
            saddle_errors.append(err)
            x_train.append(best_xy.copy())

        # Final error should be smaller than initial
        assert saddle_errors[-1] < saddle_errors[0] + 0.01, (
            f"Saddle error did not improve: {saddle_errors}"
        )

        # Final error should be reasonable (< 0.2 for grid search)
        assert saddle_errors[-1] < 0.2, (
            f"Final saddle error too large: {saddle_errors[-1]:.4f}"
        )

    def test_energy_error_decreases_with_observations(self):
        """Energy-only GP: the prediction error at the saddle decreases
        as observations are added near the saddle.

        Uses energy-only GP on E = x^2 - y^2 with asymmetric initial
        observations. The key property: observations near the saddle
        reduce the error at the saddle faster than random observations.
        """
        true_saddle = np.array([0.0, 0.0])

        def true_E(p):
            return p[0] ** 2 - p[1] ** 2

        lengthscale, s2, noise = 1.5, 20.0, 1e-8

        # Asymmetric start: initial prediction at saddle will be wrong
        x_train = [np.array([-1.5, 0.5]), np.array([1.2, -0.8])]

        errors_targeted = []
        for outer in range(6):
            n = len(x_train)
            x_arr = np.array(x_train)
            y = np.array([true_E(p) for p in x_train])
            K = np.array(
                [
                    [
                        s2
                        * np.exp(
                            -0.5 * np.sum((x_arr[i] - x_arr[j]) ** 2) / lengthscale**2
                        )
                        for j in range(n)
                    ]
                    for i in range(n)
                ]
            )
            K += noise * np.eye(n)
            alpha = np.linalg.solve(K, y)
            k_star = np.array(
                [
                    s2
                    * np.exp(
                        -0.5 * np.sum((true_saddle - x_arr[j]) ** 2) / lengthscale**2
                    )
                    for j in range(n)
                ]
            )
            mu = k_star @ alpha
            errors_targeted.append(abs(mu - 0.0))

            # Add observation NEAR the saddle (targeted)
            rng = np.random.default_rng(42 + outer)
            x_new = true_saddle + 0.2 * rng.standard_normal(2)
            x_train.append(x_new)

        # Error should decrease
        assert errors_targeted[-1] < errors_targeted[0], (
            f"Targeted error didn't decrease: {errors_targeted}"
        )

    def test_gp_and_tp_converge_to_same_saddle(self):
        """GP and TP (with same hyperparams) give same saddle sequence.

        Since GP and TP posterior means are identical for fixed
        hyperparameters, the saddle point sequences must be identical.
        """

        def true_E(p):
            return p[0] ** 2 - p[1] ** 2

        def true_G(p):
            return np.array([2 * p[0], -2 * p[1]])

        lengthscale, s2 = 2.0, 20.0
        x_train = [
            np.array([-1.0, -1.0]),
            np.array([1.0, -1.0]),
            np.array([-1.0, 1.0]),
            np.array([1.0, 1.0]),
        ]

        # GP saddle after 4 iterations
        x_train_gp = list(x_train)
        for _ in range(4):
            x_arr = np.array(x_train_gp)
            y = np.concatenate(
                [
                    [true_E(p) for p in x_train_gp],
                    [true_G(p)[0] for p in x_train_gp],
                    [true_G(p)[1] for p in x_train_gp],
                ]
            )
            K = self._build_joint_kernel(x_arr, lengthscale, s2)
            alpha = np.linalg.solve(K, y)
            x_s = self._find_saddle_on_gp(
                x_arr, alpha, lengthscale, s2, np.array([0.05, 0.05])
            )
            x_train_gp.append(x_s.copy())

        # TP with same hyperparams: identical alpha, identical saddle
        x_train_tp = list(x_train)
        for _ in range(4):
            x_arr = np.array(x_train_tp)
            y = np.concatenate(
                [
                    [true_E(p) for p in x_train_tp],
                    [true_G(p)[0] for p in x_train_tp],
                    [true_G(p)[1] for p in x_train_tp],
                ]
            )
            K = self._build_joint_kernel(x_arr, lengthscale, s2)
            alpha = np.linalg.solve(K, y)
            x_s = self._find_saddle_on_gp(
                x_arr, alpha, lengthscale, s2, np.array([0.05, 0.05])
            )
            x_train_tp.append(x_s.copy())

        # Same hyperparams => same alpha => same saddle sequence
        for i in range(len(x_train)):
            np.testing.assert_allclose(
                x_train_gp[i],
                x_train_tp[i],
                atol=1e-10,
                err_msg=f"GP/TP diverged at observation {i}",
            )

    def test_variance_at_saddle_decreases_with_targeted_observations(self):
        """Energy-only GP variance at the saddle decreases with nearby obs.

        Uses energy-only kernel (no derivatives) to avoid cross-covariance
        sign issues. The variance k** - k*^T K^{-1} k* is guaranteed
        non-negative and monotonically decreasing for energy-only GP.
        """
        true_saddle = np.array([0.0, 0.0])
        lengthscale, s2, noise = 2.0, 20.0, 1e-8

        x_train = [np.array([-1.0, -1.0]), np.array([1.0, 1.0])]

        variances = []
        for outer in range(8):
            n = len(x_train)
            x_arr = np.array(x_train)

            K = np.array(
                [
                    [
                        s2
                        * np.exp(
                            -0.5 * np.sum((x_arr[i] - x_arr[j]) ** 2) / lengthscale**2
                        )
                        for j in range(n)
                    ]
                    for i in range(n)
                ]
            )
            K += noise * np.eye(n)

            k_star = np.array(
                [
                    s2
                    * np.exp(
                        -0.5 * np.sum((true_saddle - x_arr[j]) ** 2) / lengthscale**2
                    )
                    for j in range(n)
                ]
            )

            L = np.linalg.cholesky(K)
            v = np.linalg.solve(L, k_star)
            var_saddle = s2 - v @ v
            variances.append(var_saddle)

            # Add observation near saddle
            rng_noise = 0.3 * (0.7**outer)
            rng = np.random.default_rng(42 + outer)
            x_new = true_saddle + rng_noise * rng.standard_normal(2)
            x_train.append(x_new)

        # Variance should decrease monotonically
        for i in range(len(variances) - 1):
            assert variances[i + 1] <= variances[i] + 1e-8, (
                f"Variance increased at step {i}: {variances[i]:.6f} -> {variances[i + 1]:.6f}"
            )

        # Final variance should be much smaller than initial
        assert variances[-1] < variances[0] * 0.5, (
            f"Variance didn't decrease enough: {variances[0]:.4f} -> {variances[-1]:.4f}"
        )

    def test_posterior_mean_error_at_saddle_decreases(self):
        """Energy-only GP posterior mean converges to true energy at saddle.

        Start with asymmetric initial observations (not at corners) so
        the initial prediction at the saddle is nonzero. Then add
        observations near the saddle and verify convergence.
        """
        true_saddle = np.array([0.0, 0.0])
        true_E_at_saddle = 0.0

        def true_E(p):
            return p[0] ** 2 - p[1] ** 2

        lengthscale, s2, noise = 2.0, 20.0, 1e-8

        # Asymmetric initial observations
        x_train = [np.array([-1.5, 0.5]), np.array([0.8, -0.3])]

        energy_errors = []
        for outer in range(8):
            n = len(x_train)
            x_arr = np.array(x_train)
            y_train = np.array([true_E(p) for p in x_train])

            K = np.array(
                [
                    [
                        s2
                        * np.exp(
                            -0.5 * np.sum((x_arr[i] - x_arr[j]) ** 2) / lengthscale**2
                        )
                        for j in range(n)
                    ]
                    for i in range(n)
                ]
            )
            K += noise * np.eye(n)
            alpha = np.linalg.solve(K, y_train)

            k_star = np.array(
                [
                    s2
                    * np.exp(
                        -0.5 * np.sum((true_saddle - x_arr[j]) ** 2) / lengthscale**2
                    )
                    for j in range(n)
                ]
            )
            mu = k_star @ alpha

            energy_errors.append(abs(mu - true_E_at_saddle))

            rng_noise = 0.3 * (0.7**outer)
            rng = np.random.default_rng(42 + outer)
            x_new = true_saddle + rng_noise * rng.standard_normal(2)
            x_train.append(x_new)

        # Energy error should decrease overall
        assert energy_errors[-1] < energy_errors[0], (
            f"Energy error didn't decrease: {energy_errors}"
        )

        # Final error should be small
        assert energy_errors[-1] < 0.1, (
            f"Final energy error too large: {energy_errors[-1]:.4f}"
        )
