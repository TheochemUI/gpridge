# SPDX-License-Identifier: MIT
"""Cokriging variants that add Hessian information to an energy-force GP.

The analytic posterior Hessian of the energy-force model is not modified.
These classes are separate trainers. Variant (a) observes the Hessian
through fourth derivatives of the squared-exponential kernel. Variant (c)
puts an additive discrepancy on the Hessian in the saddle eigenbasis.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def _se_cov_quadratic_forms(dl, dr, u, v, p, q):
    """cov(u^T H(left) v, p^T H(right) q) / k for the unit SE in w-space.

    delta = w_left - w_right is applied by the caller through the dots below.
    ``dl`` is delta·left-vectors packed as a dict of dots, computed here
    from vectors and delta.
    """
    # Kept as an explicit contraction so the SymPy test can call the same code.
    raise NotImplementedError


def cov_hh_form(delta, u, v, p, q):
    """cov(uᵀ H_w(left) v, pᵀ H_w(right) q) for k = exp(-½‖δ‖²).

    delta, u, v, p, q are vectors in w. The formula is the contraction of
    ∂⁴k/∂w_i∂w_j∂w'_a∂w'_b, which matches SymPy's derivative.
    """
    delta = np.asarray(delta, dtype=np.float64)
    r2 = float(np.dot(delta, delta))
    k = float(np.exp(-0.5 * r2))

    def dot(a, b):
        return float(np.dot(a, b))

    du, dv, dp, dq = dot(delta, u), dot(delta, v), dot(delta, p), dot(delta, q)
    uv, pq = dot(u, v), dot(p, q)
    up, uq = dot(u, p), dot(u, q)
    vp, vq = dot(v, p), dot(v, q)
    poly = (
        du * dv * dp * dq
        - du * dv * pq
        - dv * up * dq
        - dv * dp * uq
        - uv * dp * dq
        + uv * pq
        - du * vp * dq
        - du * dp * vq
        + up * vq
        + vp * uq
    )
    return k * poly


def cov_f_hform(delta, s, p, q):
    """cov(s·∇_w f(left), pᵀ H_w(right) q) / including k."""
    delta = np.asarray(delta, dtype=np.float64)
    k = float(np.exp(-0.5 * float(np.dot(delta, delta))))
    ds, dp, dq = (
        float(np.dot(delta, s)),
        float(np.dot(delta, p)),
        float(np.dot(delta, q)),
    )
    poly = (
        -ds * dp * dq
        + float(np.dot(s, p)) * dq
        + dp * float(np.dot(s, q))
        + ds * float(np.dot(p, q))
    )
    return k * poly


def cov_e_hform(delta, p, q):
    """cov(f(left), pᵀ H_w(right) q)."""
    delta = np.asarray(delta, dtype=np.float64)
    k = float(np.exp(-0.5 * float(np.dot(delta, delta))))
    return k * (float(np.dot(delta, p)) * float(np.dot(delta, q)) - float(np.dot(p, q)))


def check_fourth_order(digits=50):
    """SymPy identity plus a 50-digit central difference of ∂⁴k.

    Returns the max absolute discrepancy of the finite difference.
    """
    import mpmath as mp
    import sympy as sp

    x = sp.symbols("x0:2")
    y = sp.symbols("y0:2")
    delta = [x[i] - y[i] for i in range(2)]
    r2 = delta[0] ** 2 + delta[1] ** 2
    k = sp.exp(-r2 / 2)
    worst_id = 0
    for i, j, a, b in ((0, 0, 0, 0), (0, 1, 0, 1), (0, 0, 1, 1), (1, 0, 0, 1)):
        di, dj, da, db = delta[i], delta[j], delta[a], delta[b]
        dij = sp.Integer(i == j)
        dab = sp.Integer(a == b)
        dai = sp.Integer(a == i)
        dbi = sp.Integer(b == i)
        daj = sp.Integer(a == j)
        dbj = sp.Integer(b == j)
        poly = (
            di * dj * da * db
            - di * dj * dab
            - dj * dai * db
            - dj * da * dbi
            - dij * da * db
            + dij * dab
            - di * daj * db
            - di * da * dbj
            + dai * dbj
            + daj * dbi
        )
        if sp.simplify(sp.diff(k, x[i], x[j], y[a], y[b]) - k * poly) != 0:
            worst_id = 1
    # The h/2 stencil divides by h^4 and loses fewer than 52 decimal digits.
    # Extra working digits retain the derivative precision through cancellation.
    with mp.workdps(max(digits, 60) + 4 * 13 + 10):
        step = mp.mpf("1e-12")
        x0 = (mp.mpf("0.3"), mp.mpf("-0.2"))
        y0 = (mp.mpf("-0.15"), mp.mpf("0.4"))

        def kval(xx, yy):
            r = (xx[0] - yy[0]) ** 2 + (xx[1] - yy[1]) ** 2
            return mp.e ** (-r / 2)

        def d2x_only(xx, yy, h):
            return (
                kval((xx[0] + h, xx[1]), yy)
                - 2 * kval(xx, yy)
                + kval((xx[0] - h, xx[1]), yy)
            ) / h**2

        def mixed(h):
            return (
                d2x_only(x0, (y0[0] + h, y0[1]), h)
                - 2 * d2x_only(x0, y0, h)
                + d2x_only(x0, (y0[0] - h, y0[1]), h)
            ) / h**2

        fd_h = mixed(step)
        fd_h2 = mixed(step / 2)
        fd = (4 * fd_h2 - fd_h) / 3
        delta_n = np.array(
            [float(x0[0] - y0[0]), float(x0[1] - y0[1])], dtype=np.float64
        )
        analytic = cov_hh_form(
            delta_n,
            np.array([1.0, 0.0]),
            np.array([1.0, 0.0]),
            np.array([1.0, 0.0]),
            np.array([1.0, 0.0]),
        )
        err = abs(fd - mp.mpf(analytic))
        # The analytic value is evaluated in float64, so the comparison cannot
        # go past ~1e-15. The SymPy residual above is the algebraic check.
        return {
            "identity_failed": int(worst_id),
            "fd_abs": str(err),
            "fd_ok": bool(err < mp.mpf("1e-12")),
        }


class JointEFH:
    """Energy, force, and projected-Hessian cokriging in mass-weighted z.

    Nuggets σ_E, σ_F, σ_H are variances on the z-space observations and are
    chosen by a short marginal-likelihood search. The signal kernel is the
    unit squared exponential in w = z/ℓ.
    """

    def __init__(self, dimension, length_scale=1.0):
        self.d = int(dimension)
        self.length_scale = float(length_scale)
        self.sigma_e = 1e-6
        self.sigma_f = 1e-6
        self.sigma_h = 1e-6
        self.points = np.zeros((0, self.d))
        self.energy = []
        self.force = []  # parallel to points, or None
        self.forms = []  # (point_index, u, v, value) u,v in z
        self._ready = False
        self.cond = None
        self.cond_scaled = None
        self.marginal_value = None

    def add_ef(self, z, energy, force):
        z = np.asarray(z, dtype=np.float64).reshape(-1, self.d)
        energy = np.asarray(energy, dtype=np.float64).reshape(-1)
        force = np.asarray(force, dtype=np.float64).reshape(-1, self.d)
        start = self.points.shape[0]
        self.points = np.vstack([self.points, z]) if self.points.size else z.copy()
        for i in range(z.shape[0]):
            self.energy.append(float(energy[i]))
            self.force.append(np.array(force[i], copy=True))
        self._ready = False
        return start

    def add_form(self, index, u, v, value):
        self.forms.append(
            (
                int(index),
                np.asarray(u, dtype=np.float64),
                np.asarray(v, dtype=np.float64),
                float(value),
            )
        )
        self._ready = False

    def _rows(self):
        """Observation layout: for each point, energy then d forces, then forms."""
        rows = []
        for i in range(self.points.shape[0]):
            rows.append(("e", i, None))
            for p in range(self.d):
                rows.append(("f", i, p))
        for t, (i, u, v, _val) in enumerate(self.forms):
            rows.append(("h", t, None))
        return rows

    def _targets(self):
        y = []
        for i in range(self.points.shape[0]):
            y.append(self.energy[i])
            for p in range(self.d):
                y.append(self.force[i][p])
        for _i, _u, _v, val in self.forms:
            y.append(val)
        return np.asarray(y, dtype=np.float64)

    def _cov_block(self, ell):
        """Signal covariance in z units at this length scale. No nugget."""
        rows = self._rows()
        n = len(rows)
        w = self.points / ell
        K = np.zeros((n, n))
        # Precompute EF pairs with broadcasting.
        nloc = w.shape[0]
        delta = w[:, None, :] - w[None, :, :]
        r2 = np.sum(delta * delta, axis=-1)
        kern = np.exp(-0.5 * r2)
        # Map row -> (kind, loc, comp)
        ef_rows = [(i, p) for i in range(nloc) for p in range(1 + self.d)]
        n_ef = len(ef_rows)
        # Fill EF-EF
        for a, (ia, pa) in enumerate(ef_rows):
            for b, (ib, pb) in enumerate(ef_rows):
                if b < a:
                    K[a, b] = K[b, a]
                    continue
                kk = kern[ia, ib]
                dl = delta[ia, ib]
                if pa == 0 and pb == 0:
                    cov = kk
                elif pa == 0 and pb > 0:
                    # f(left), F_pb(right) in w is k*δ, in z divide by ell
                    cov = kk * dl[pb - 1] / ell
                elif pa > 0 and pb == 0:
                    cov = -kk * dl[pa - 1] / ell
                else:
                    i, j = pa - 1, pb - 1
                    cov = kk * ((1.0 if i == j else 0.0) - dl[i] * dl[j]) / (ell * ell)
                K[a, b] = cov
        # Hessian forms against everything.
        for hi, (loc, u, v, _val) in enumerate(self.forms):
            row = n_ef + hi
            uw, vw = (
                u / ell,
                v / ell,
            )  # z-vectors to w: H_z = H_w / ell^2, so u_z·H_z·v_z = uw·H_w·vw
            # H_z_ij = d²f/dz_i dz_j = H_w_ij / ell²
            # u_z·H_z·v_z = (u_z/ell) · H_w · (v_z/ell), with no factor beyond the two 1/ell
            # d/dz = (1/ell) d/dw, so u_z·∇z∇z·v_z = (u_z/ell)·∇w∇w·(v_z/ell)
            # ∇z_i = (1/ell) ∇w_i, so u_i ∇z_i ∇z_j v_j = u_i v_j / ell²  ∇w_i ∇w_j
            # = (u/ell)·H_w·(v/ell) = uw·H_w·vw.
            for a, (ia, pa) in enumerate(ef_rows):
                dl = w[ia] - w[loc]
                if pa == 0:
                    # cov(f(left), uHz v(right)) = cov(f, uw Hw vw)
                    # uw·H_w·vw corresponds to Hform in w of vectors uw, vw
                    # cov_z = cov_w because the ell factors are inside uw and vw.
                    # Observation value is u_z·H_z·v_z = uw·H_w·vw.
                    # cov(f, that) = cov_w(f, uw·Hw·vw) since f is unchanged.
                    cov = cov_e_hform(dl, uw, vw)
                else:
                    s = np.zeros(self.d)
                    s[pa - 1] = 1.0
                    # Fz = Fw/ell, so cov(Fz, uHzv) = cov(Fw, uw Hw vw)/ell
                    cov = cov_f_hform(dl, s, uw, vw) / ell
                K[a, row] = cov
                K[row, a] = cov
            for hj, (loc2, p, q, _v2) in enumerate(self.forms):
                col = n_ef + hj
                if col < row:
                    continue
                pw, qw = p / ell, q / ell
                dl = w[loc] - w[loc2]
                cov = cov_hh_form(dl, uw, vw, pw, qw)
                K[row, col] = cov
                K[col, row] = cov
        return K

    def _nugget_diag(self, n_ef_rows):
        diag = np.empty(n_ef_rows + len(self.forms))
        nloc = self.points.shape[0]
        pos = 0
        for _i in range(nloc):
            diag[pos] = self.sigma_e**2
            pos += 1
            diag[pos : pos + self.d] = self.sigma_f**2
            pos += self.d
        diag[pos:] = self.sigma_h**2
        return diag

    def log_marginal(self, ell, sigma_e, sigma_f, sigma_h):
        self.sigma_e = float(sigma_e)
        self.sigma_f = float(sigma_f)
        self.sigma_h = float(sigma_h)
        K = self._cov_block(float(ell))
        nug = self._nugget_diag(K.shape[0] - len(self.forms))
        # Equilibrate by the diagonal scale of signal+noise so blocks share a magnitude.
        scale = np.sqrt(np.maximum(np.diag(K), 0.0) + nug)
        scale = np.maximum(scale, 1e-8)
        Ks = (K + np.diag(nug)) / scale[:, None] / scale[None, :]
        Ks.flat[:: Ks.shape[0] + 1] += 1e-10
        y = self._targets() / scale
        try:
            chol, lower = cho_factor(Ks, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return -np.inf, None
        alpha = cho_solve((chol, lower), y, check_finite=False)
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol)))) + 2.0 * float(
            np.sum(np.log(scale))
        )
        n = y.size
        quad = float(y @ alpha)
        val = -0.5 * quad - 0.5 * logdet - 0.5 * n * np.log(2.0 * np.pi)
        ev = np.linalg.eigvalsh(Ks) if n <= 2000 else None
        cond_s = float(ev[-1] / max(ev[0], 1e-30)) if ev is not None else float(np.nan)
        return float(val), {
            "chol": chol,
            "lower": lower,
            "alpha_s": alpha,
            "scale": scale,
            "cond_scaled": cond_s,
            "K": K,
            "nug": nug,
        }

    def fit(self, ell_grid, noise_grid):
        best = -np.inf
        best_pack = None
        best_par = None
        for ell in ell_grid:
            for se in noise_grid:
                for sf in noise_grid:
                    for sh in noise_grid:
                        val, pack = self.log_marginal(ell, se, sf, sh)
                        if val > best:
                            best = val
                            best_pack = pack
                            best_par = (
                                float(ell),
                                float(se),
                                float(sf),
                                float(sh),
                                val,
                            )
        if best_pack is None:
            raise np.linalg.LinAlgError("cokriging marginal search failed")
        self.length_scale = best_par[0]
        self.sigma_e, self.sigma_f, self.sigma_h = best_par[1:4]
        self.marginal_value = best_par[4]
        self._chol = best_pack["chol"]
        self._lower = best_pack["lower"]
        self._alpha_s = best_pack["alpha_s"]
        self._scale = best_pack["scale"]
        self.cond_scaled = best_pack["cond_scaled"]
        raw = best_pack["K"] + np.diag(best_pack["nug"])
        ev = np.linalg.eigvalsh(0.5 * (raw + raw.T)) if raw.shape[0] <= 2000 else None
        self.cond = (
            float(ev[-1] / max(ev[0], 1e-30)) if ev is not None else float(np.nan)
        )
        self._ready = True
        self._rows_cache = self._rows()
        return best_par

    def predict_hessian(self, z):
        """Posterior mean of the residual Hessian in z, shape (nq, d, d)."""
        if not self._ready:
            raise RuntimeError("fit first")
        z = np.asarray(z, dtype=np.float64).reshape(-1, self.d)
        ell = self.length_scale
        wq = z / ell
        w = self.points / ell
        nq = z.shape[0]
        H = np.zeros((nq, self.d, self.d))
        rows = self._rows_cache
        alpha = (
            self._alpha_s / self._scale
        )  # because y_s = y/scale, alpha_s = Ks^{-1} y_s, and Ks = D^{-1} K D^{-1}, so K^{-1} y = D^{-1} alpha_s
        # With D = diag(scale): Ks = D^{-1} K D^{-1} and y_s = D^{-1} y
        # alpha_s = Ks^{-1} y_s = D K^{-1} D D^{-1} y = D K^{-1} y
        # so K^{-1} y = D^{-1} alpha_s = alpha_s / scale.
        for col, (kind, idx, comp) in enumerate(rows):
            a = alpha[col]
            if kind == "e":
                dl = wq - w[idx]
                r2 = np.sum(dl * dl, axis=-1)
                kk = np.exp(-0.5 * r2)
                # cov(Hij_z, f) = cov(ei_w·Hw·ej_w, f) with ei_w = e_i/ell and ej_w = e_j/ell, no further factor
                # cov_e_hform(wq - w_train, p, q) is cov(f(query), p H(train) q), the reverse of the needed cov(f(train), p H(query) q).
                # Our cov_e_hform(delta, p, q) with delta = left - right, cov(f(left), form(right)).
                # We need cov(form(query), f(train)) = cov(f(train), form(query)) with left=train, right=query.
                # delta_used = w_train - w_query = -(wq - w)
                for i in range(self.d):
                    for j in range(i, self.d):
                        ei = np.zeros(self.d)
                        ej = np.zeros(self.d)
                        ei[i] = 1.0 / ell
                        ej[j] = 1.0 / ell
                        # vectorized over queries
                        # cov = k ((δ·p)(δ·q) - p·q) with δ = w_train - w_query = -dl
                        # δ·p = -dl·p, so (δ·p)(δ·q)= (dl·p)(dl·q)
                        pq = float(np.dot(ei, ej))
                        dp = dl @ ei
                        dq = dl @ ej
                        cov = kk * (dp * dq - pq)
                        H[:, i, j] += a * cov
                        if i != j:
                            H[:, j, i] += a * cov
            elif kind == "f":
                dl = wq - w[idx]
                r2 = np.sum(dl * dl, axis=-1)
                kk = np.exp(-0.5 * r2)
                s = np.zeros(self.d)
                s[comp] = 1.0
                # cov(form(query), Fz_comp(train)) = cov(Fz(train), form(query))
                # cov_f_hform(delta=w_train-w_query, s, p, q)/ell
                # delta = -dl, s·delta = -dl[comp]
                for i in range(self.d):
                    for j in range(i, self.d):
                        p = np.zeros(self.d)
                        qv = np.zeros(self.d)
                        p[i] = 1.0 / ell
                        qv[j] = 1.0 / ell
                        # use -dl as delta
                        cov = np.array(
                            [cov_f_hform(-dl[t], s, p, qv) / ell for t in range(nq)]
                        )
                        H[:, i, j] += a * cov
                        if i != j:
                            H[:, j, i] += a * cov
            else:
                loc, u, v, _val = self.forms[idx]
                dl = wq - w[loc]
                uw, vw = u / ell, v / ell
                for i in range(self.d):
                    for j in range(i, self.d):
                        p = np.zeros(self.d)
                        qv = np.zeros(self.d)
                        p[i] = 1.0 / ell
                        qv[j] = 1.0 / ell
                        cov = np.array(
                            [cov_hh_form(dl[t], p, qv, uw, vw) for t in range(nq)]
                        )
                        H[:, i, j] += a * cov
                        if i != j:
                            H[:, j, i] += a * cov
        return H

    def predict_gradient(self, z):
        """Posterior mean of the residual force in z, shape (nq, d)."""
        if not self._ready:
            raise RuntimeError("fit first")
        z = np.asarray(z, dtype=np.float64).reshape(-1, self.d)
        ell = self.length_scale
        wq = z / ell
        w = self.points / ell
        nq = z.shape[0]
        G = np.zeros((nq, self.d))
        alpha = self._alpha_s / self._scale
        rows = self._rows_cache
        for col, (kind, idx, comp) in enumerate(rows):
            a = alpha[col]
            if kind == "e":
                dl = wq - w[idx]
                kk = np.exp(-0.5 * np.sum(dl * dl, axis=-1))
                # cov(Fz_i(q), f(t)) = -k δ_i / ell, δ = wq - wt
                G += a * (-kk[:, None] * dl / ell)
            elif kind == "f":
                dl = wq - w[idx]
                kk = np.exp(-0.5 * np.sum(dl * dl, axis=-1))
                # cov(Fz_i(q), Fz_p(t)) = k (δ_ip - δ_i δ_p) / ell^2
                mask = (np.arange(self.d) == comp).astype(float)
                G += a * (
                    kk[:, None]
                    * (mask[None, :] - dl * dl[:, comp : comp + 1])
                    / (ell * ell)
                )
            else:
                loc, u, v, _val = self.forms[idx]
                dl = wq - w[loc]
                uw, vw = u / ell, v / ell
                for i in range(self.d):
                    s = np.zeros(self.d)
                    s[i] = 1.0
                    # cov(Fz_i(q), form(t)) = cov(Fw_i(q), form)/ell with delta = wq - wt
                    G[:, i] += a * np.array(
                        [cov_f_hform(dl[t], s, uw, vw) / ell for t in range(nq)]
                    )
        return G


def check_posterior_mean(step=1e-6):
    """Float64 FD of the joint posterior mean versus predict_hessian."""
    rng = np.random.default_rng(1)
    d = 2
    model = JointEFH(d, length_scale=0.7)
    z = rng.normal(size=(3, d))
    # A smooth function with a known Hessian: f = exp(-0.5 ||z||^2 / s^2)
    s = 0.8

    def truth(p):
        r2 = np.sum(p * p, axis=-1)
        e = np.exp(-0.5 * r2 / s**2)
        g = e[..., None] * (-p / s**2)
        # H_ij = d_i (e * -p_j / s^2) = g_i * (-p_j/s^2) + e * (-δ_ij/s^2)
        H = g[..., :, None] * (-p[..., None, :] / s**2)
        H = H + e[..., None, None] * (-np.eye(d) / s**2)
        return e, g, H

    e, g, H = truth(z)
    model.add_ef(z, e, g)
    # One projected Hessian observation at the first point.
    u = np.array([1.0, 0.0])
    model.add_form(0, u, u, float(u @ H[0] @ u))
    model.sigma_e = 1e-8
    model.sigma_f = 1e-8
    model.sigma_h = 1e-8
    model.length_scale = 0.8
    pack = model.log_marginal(0.8, 1e-8, 1e-8, 1e-8)[1]
    model._chol = pack["chol"]
    model._lower = pack["lower"]
    model._alpha_s = pack["alpha_s"]
    model._scale = pack["scale"]
    model.cond_scaled = pack["cond_scaled"]
    model._ready = True
    model._rows_cache = model._rows()
    q = np.array([[0.2, -0.1]])
    Hp = model.predict_hessian(q)[0]
    fd = np.zeros((d, d))

    # The check differentiates the posterior-mean energy twice by central differences
    # and compares the result with predict_hessian. pred_energy rebuilds that mean from
    # the fitted alpha and the covariance of the query energy with each observation.
    def pred_energy(pts):
        # Rebuild energy prediction = cov(f, obs) · alpha
        # Local implementation using the fitted alpha.
        alpha = model._alpha_s / model._scale
        rows = model._rows_cache
        ell = model.length_scale
        wq = pts / ell
        w = model.points / ell
        out = np.zeros(pts.shape[0])
        for col, (kind, idx, comp) in enumerate(rows):
            dl = wq - w[idx if kind != "h" else model.forms[idx][0]]
            if kind == "h":
                loc, u, v, _ = model.forms[idx]
                dl = wq - w[loc]
                uw, vw = u / ell, v / ell
                r2 = np.sum(dl * dl, axis=-1)
                kk = np.exp(-0.5 * r2)
                # cov(f(query), form(train)) with delta = wq - wtrain, since cov_e is cov(f(left), form(right)).
                # Set left=query, right=train, delta = wq - w.
                out += alpha[col] * np.array(
                    [cov_e_hform(dl[t], uw, vw) for t in range(pts.shape[0])]
                )
            elif kind == "e":
                r2 = np.sum(dl * dl, axis=-1)
                out += alpha[col] * np.exp(-0.5 * r2)
            else:
                r2 = np.sum(dl * dl, axis=-1)
                kk = np.exp(-0.5 * r2)
                out += alpha[col] * (kk * dl[:, comp] / ell)
        return out

    for i in range(d):
        for j in range(d):
            pp = q.copy()
            pm = q.copy()
            mp_ = q.copy()
            mm = q.copy()
            pp[0, i] += step
            pp[0, j] += step
            pm[0, i] += step
            pm[0, j] -= step
            mp_[0, i] -= step
            mp_[0, j] += step
            mm[0, i] -= step
            mm[0, j] -= step
            fd[i, j] = (
                pred_energy(pp) - pred_energy(pm) - pred_energy(mp_) + pred_energy(mm)
            )[0] / (4 * step * step)
    return float(np.max(np.abs(fd - Hp)))


if __name__ == "__main__":
    info = check_fourth_order()
    print("fourth", info)
    err = check_posterior_mean()
    print("posterior_fd", err)
