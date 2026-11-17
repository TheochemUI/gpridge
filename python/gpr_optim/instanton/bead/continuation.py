"""Pseudo-arclength continuation of a half-ring instanton in beta = 1/kT.

The predictor is the unit tangent of F(u, beta) = 0. Its beta derivative is
the SymPy identity dF/dbeta = -(2 s / beta) M L(u); the geometry part is the
Eckart-bordered solve of that linear system. The corrector is Newton on the
half-ring with the arclength constraint

    t_y · (y - y_pred) + scale^2 t_beta (beta - beta_pred) = 0

as an extra row. The odd sector is not a variable, which is the phase
condition. At the pitchfork beta_c(N) = 2 N sin(pi/N) / omega the tangent
turns over and the path is switched onto the collapsed saddle, using the
saddle's imaginary-frequency eigenvector as the kernel of the bifurcation.
"""

import numpy as np

from .ring import (
    GRAD_TOL,
    KB,
    Ring,
    analyze,
    beta_c_of,
    fourier_resample,
    kappa_parabolic,
    saddle_spectrum,
    tangent_even,
)


def _y_of(ring):
    return (ring.u * np.sqrt(ring.mass) * ring.c[:, None]).reshape(-1)


def _radius(u, x_s, mass):
    d = (u - x_s) * np.sqrt(mass)
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


def cosine_seed(x_s, mode_cart, m, amp):
    k = np.arange(m, dtype=float)
    shape = np.cos(np.pi * k / (m - 1))
    return x_s[None, :] + amp * shape[:, None] * mode_cart[None, :]


def m_from_n(n):
    return max(4, int(np.ceil((int(np.ceil(n)) + 2) / 2.0)))


def n_required(beta, omega, c2, tol_log):
    """Bead count from exponential pinning and the even-in-1/N truncation.

    Pinning: the trapezoidal error of a periodic orbit with analyticity
    half-width a = 1/omega is exp(-2 pi a N / beta). N is chosen so that
    this factor is below the phase cut 1e-9. The even-in-1/N law says the
    leading error of log kappa is c2/N^2, with no odd powers, so N is also
    chosen so that abs(c2)/N^2 is below tol_log.
    """
    lam = np.log(1.0 / 1e-9)
    n_pin = lam * beta * omega / (2.0 * np.pi)
    n_even = np.sqrt(abs(c2) / tol_log) if c2 and tol_log > 0 else 0.0
    return float(max(n_pin, n_even, 8.0))


class Solver:
    def __init__(self, pes, mass, saddle, expect_rank, cap=0.15):
        self.pes = pes
        self.mass = np.asarray(mass, float)
        self.saddle = saddle
        self.expect_rank = expect_rank
        self.cap = cap
        self.x_s = np.asarray(saddle["x"], float)

    def _polish_step(self, u, beta, e, g, h):
        ring = Ring(u, beta, self.mass)
        q, _, rank = ring.even_eckart()
        from .ring import solve_even

        dy = solve_even(ring, h, -ring.gradient(g), q if rank else None)
        step = ring.from_even(dy)
        peak = float(np.max(np.abs(step)))
        if peak > self.cap:
            step *= self.cap / peak
        return step, peak

    def fixed_beta(self, u, beta, tol=GRAD_TOL, max_iter=14, freeze=3):
        """Newton at fixed beta. The PES Hessian is frozen for ``freeze`` steps.

        A rejected line search refreshes the Hessian once and retries.
        """
        hist = []
        e = g = h = None
        since = freeze
        for it in range(max_iter):
            want = h is None or since >= freeze
            e, g, hn = self.pes.eval(u, hessian=want)
            if want:
                h = hn
                since = 0
            else:
                since += 1
            ring = Ring(u, beta, self.mass)
            gmax = ring.max_mw_gradient(g)
            hist.append({"iter": it, "gradient": gmax, "beta": beta, "hessian": want})
            if gmax < tol:
                if not want:
                    e, g, h = self.pes.eval(u, hessian=True)
                return {
                    "u": u,
                    "e": e,
                    "g": g,
                    "h": h,
                    "beta": beta,
                    "hist": hist,
                    "converged": True,
                }
            step, peak = self._polish_step(u, beta, e, g, h)
            if not np.isfinite(peak) or peak == 0.0:
                break
            accepted, u, e, g = self._accept_step(u, beta, step, gmax)
            if accepted:
                continue
            if not want:
                e, g, h = self.pes.eval(u, hessian=True)
                since = 0
                step, peak = self._polish_step(u, beta, e, g, h)
                accepted, u, e, g = self._accept_step(u, beta, step, gmax)
            if not accepted:
                hist.append({"iter": it, "rejected": True, "gradient": gmax})
                break
        if h is None or e is None:
            e, g, h = self.pes.eval(u, hessian=True)
        gmax = Ring(u, beta, self.mass).max_mw_gradient(g)
        hist.append({"iter": len(hist), "gradient": gmax, "final": True})
        return {
            "u": u,
            "e": e,
            "g": g,
            "h": h,
            "beta": beta,
            "hist": hist,
            "converged": bool(gmax < tol),
        }

    def _accept_step(self, u, beta, step, gmax):
        scale = 1.0
        for _ in range(8):
            trial = u + scale * step
            et, gt, _ = self.pes.eval(trial, hessian=False)
            gt_max = Ring(trial, beta, self.mass).max_mw_gradient(gt)
            if np.isfinite(gt_max) and gt_max < gmax:
                return True, trial, et, gt
            scale *= 0.5
        return False, u, None, None

    def arclength(
        self, u, beta, t_y, t_b, scale, u_pred, beta_pred, tol=GRAD_TOL, max_iter=12
    ):
        """Newton on F(u, beta)=0 plus the arclength row. t_y is an even vector."""
        hist = []
        y_pred = _y_of(Ring(u_pred, beta_pred, self.mass))
        tbw = scale**2 * t_b
        e = g = h = None
        for it in range(max_iter):
            # Fresh Hessian on the first iteration and after a rejection; frozen otherwise.
            e, g, hn = self.pes.eval(u, hessian=(h is None))
            if h is None:
                h = hn
            ring = Ring(u, beta, self.mass)
            gmax = ring.max_mw_gradient(g)
            y = _y_of(ring)
            psi = float(t_y @ (y - y_pred) + tbw * (beta - beta_pred))
            hist.append({"iter": it, "gradient": gmax, "psi": psi, "beta": beta})
            if gmax < tol and abs(psi) < 1e-8:
                return {
                    "u": u,
                    "e": e,
                    "g": g,
                    "h": h,
                    "beta": beta,
                    "hist": hist,
                    "converged": True,
                }
            q, _, rank = ring.even_eckart()
            a = ring.even_dense(h)
            n = a.shape[0]
            k = rank
            fbeta = ring.even_vector(ring.force_beta())
            ry = ring.even_vector(ring.gradient(g))
            dim = n + k + 1
            mat = np.zeros((dim, dim))
            mat[:n, :n] = a
            if k:
                mat[:n, n : n + k] = q
                mat[n : n + k, :n] = q.T
            mat[:n, -1] = fbeta
            mat[-1, :n] = t_y
            mat[-1, -1] = tbw
            rhs = np.zeros(dim)
            rhs[:n] = -ry
            rhs[-1] = -psi
            try:
                sol = np.linalg.solve(mat, rhs)
            except np.linalg.LinAlgError:
                hist.append({"singular": True})
                break
            dy = sol[:n]
            db = float(sol[-1])
            step = ring.from_even(dy)
            peak = float(np.max(np.abs(step)))
            if peak > self.cap:
                scale_step = self.cap / peak
                step *= scale_step
                db *= scale_step
            accepted = False
            frac = 1.0
            base = gmax + abs(psi)
            for _ in range(8):
                trial = u + frac * step
                tb = beta + frac * db
                if tb <= 0:
                    frac *= 0.5
                    continue
                et, gt, _ = self.pes.eval(trial, hessian=False)
                rt = Ring(trial, tb, self.mass)
                gm = rt.max_mw_gradient(gt)
                ps = float(t_y @ (_y_of(rt) - y_pred) + tbw * (tb - beta_pred))
                if np.isfinite(gm) and gm + abs(ps) < base:
                    u, beta = trial, tb
                    accepted = True
                    break
                frac *= 0.5
            if not accepted:
                hist.append({"rejected": True, "gradient": gmax})
                break
        e, g, h = self.pes.eval(u, hessian=True)
        gmax = Ring(u, beta, self.mass).max_mw_gradient(g)
        hist.append({"iter": len(hist), "gradient": gmax, "final": True, "beta": beta})
        return {
            "u": u,
            "e": e,
            "g": g,
            "h": h,
            "beta": beta,
            "hist": hist,
            "converged": bool(gmax < tol),
        }

    def certify(self, state):
        out = analyze(
            state["u"],
            state["e"],
            state["g"],
            state["h"],
            state["beta"],
            self.saddle,
            self.mass,
            self.expect_rank,
        )
        out["radius"] = _radius(state["u"], self.x_s, self.mass)
        out["T"] = 1.0 / (KB * state["beta"])
        return out

    def retune_n(self, u, beta, tol_log):
        """One doubling. Returns c2 of log kappa and the finer state if it certifies."""
        info = self.fixed_beta(u, beta)
        if not info["converged"]:
            return None
        coarse = self.certify(info)
        if not coarse["certificate"]["native_rate_computed"]:
            return {"c2": 0.0, "state": info, "coarse": coarse, "fine": None}
        m2 = (
            2 * u.shape[0] - 1
        )  # N -> about 2N: m' = 2m-1 gives N' = 2(2m-1)-2 = 4m-4 = 2(2m-2)
        u2 = fourier_resample(u, m2)
        info2 = self.fixed_beta(u2, beta, max_iter=10)
        fine = self.certify(info2) if info2["converged"] else None
        c2 = 0.0
        if (
            fine
            and fine["certificate"]["native_rate_computed"]
            and coarse["log_kappa"] is not None
        ):
            n1, n2 = coarse["N"], fine["N"]
            c2 = (coarse["log_kappa"] - fine["log_kappa"]) / (n1**-2 - n2**-2)
        return {
            "c2": float(c2),
            "state": info2 if fine else info,
            "coarse": coarse,
            "fine": fine,
        }


def branch_switch(solver, omega, mode_cart, m, log=print):
    """Seed the nontrivial branch just below the finite-N pitchfork."""
    n = 2 * m - 2
    beta_c = beta_c_of(n, omega)
    # A few percent below T_c(N), where the amplitude is already finite and
    # the Jacobian on the instanton branch is nonsingular.
    factors = (1.02, 1.05, 1.10, 1.20)
    amps = (0.05, 0.12, 0.3, 0.8, 2.0, 5.0, 8.0)
    best = None
    for factor in factors:
        beta = beta_c * factor
        for amp in amps:
            u0 = cosine_seed(solver.x_s, mode_cart, m, amp)
            info = solver.fixed_beta(u0, beta, tol=1e-8, max_iter=10)
            rad = _radius(info["u"], solver.x_s, solver.mass)
            gmax = info["hist"][-1]["gradient"]
            log(
                f"  seed factor {factor:.2f} amp {amp:.2f} grad {gmax:.3e} radius {rad:.3e} conv {info['converged']}"
            )
            if info["converged"] and rad > 1e-3:
                polished = solver.fixed_beta(info["u"], beta, tol=GRAD_TOL, max_iter=8)
                if (
                    polished["converged"]
                    and _radius(polished["u"], solver.x_s, solver.mass) > 1e-3
                ):
                    cert = solver.certify(polished)
                    if cert["certificate"]["native_rate_computed"]:
                        return (
                            polished,
                            cert,
                            {"factor": factor, "amp": amp, "beta_c": beta_c, "m": m},
                        )
                    best = polished
        if best is not None and best["converged"]:
            # Gradient converged but the certificate wants more beads. Keep it
            # and let the caller refine N.
            return (
                best,
                solver.certify(best),
                {
                    "factor": factor,
                    "amp": None,
                    "beta_c": beta_c,
                    "m": m,
                    "partial": True,
                },
            )
    return None, None, {"beta_c": beta_c, "m": m}


def _orient(u, x_s, mode_cart):
    if (u[0] - x_s) @ mode_cart < 0:
        return u[::-1].copy()
    return u


def march(solver, state, beta_goal, log=print, ds_beta=0.04):
    """Pseudo-arclength from state['beta'] toward beta_goal. Returns the new state."""
    u = state["u"]
    beta = state["beta"]
    guard = 0
    while abs(beta - beta_goal) / beta_goal > 2e-3 and guard < 40:
        guard += 1
        h = state.get("h")
        if h is None or h.shape[0] != u.shape[0]:
            e, g, h = solver.pes.eval(u, hessian=True)
        else:
            e, g, _ = solver.pes.eval(u, hessian=False)
        ring = Ring(u, beta, solver.mass)
        dy, _, _ = tangent_even(ring, h)
        scale = max(abs(beta), 1.0)
        nrm = float(np.sqrt(np.dot(dy, dy) + scale**2))
        t_y = dy / nrm
        t_b = 1.0 / nrm
        if np.sign(beta_goal - beta) != np.sign(t_b):
            t_y = -t_y
            t_b = -t_b
        # Cap the beta change. Near the fold t_b is small and the same ds
        # moves the geometry instead, which is the point of arclength.
        gap = beta_goal - beta
        ds = gap / t_b if abs(t_b) > 1e-14 else np.sign(gap) * 0.1 * nrm
        max_ds = abs(ds_beta * beta / t_b) if abs(t_b) > 1e-14 else 1.0
        if abs(ds) > max_ds:
            ds = np.sign(ds) * max_ds
        y = _y_of(ring)
        # Predict in even coordinates, then convert.
        y_pred = y + ds * t_y
        beta_pred = beta + ds * t_b
        u_pred = ring.from_even(y_pred)
        info = solver.arclength(u_pred, beta_pred, t_y, t_b, scale, u_pred, beta_pred)
        if not info["converged"]:
            ds_beta *= 0.5
            log(f"  arclength rejected at beta {beta:.6f}, ds_beta -> {ds_beta:.4f}")
            if ds_beta < 1e-4:
                break
            continue
        u = _orient(info["u"], solver.x_s, solver.saddle["mode_cart"])
        beta = info["beta"]
        state = info
        state["u"] = u
        log(
            f"  arc beta {beta:.6f} T {1.0 / (KB * beta):.3f} grad {info['hist'][-1]['gradient']:.3e}"
        )
        n_it = sum(
            1 for rec in info["hist"] if "gradient" in rec and "final" not in rec
        )
        if info["hist"][-1]["gradient"] < GRAD_TOL and n_it <= 2:
            ds_beta = min(0.20, ds_beta * 1.6)
        elif n_it >= 6:
            ds_beta = max(0.01, ds_beta * 0.5)
    # Exact temperature, tangent-predicted, fixed-beta corrector.
    e, g, h = solver.pes.eval(u, hessian=True)
    ring = Ring(u, beta, solver.mass)
    dy, _, _ = tangent_even(ring, h)
    delta = ring.from_even(dy * (beta_goal - beta))
    peak = float(np.max(np.abs(delta)))
    if peak > 0.4:
        delta *= 0.4 / peak
    u_pred = u + delta
    exact = solver.fixed_beta(u_pred, beta_goal, max_iter=12)
    if exact["converged"]:
        exact["u"] = _orient(exact["u"], solver.x_s, solver.saddle["mode_cart"])
        return exact
    if state["converged"] and abs(state["beta"] - beta_goal) / beta_goal < 0.02:
        return state
    return exact


def cold_newton(solver, omega, mode_cart, temperature, m, amp=5.0, max_iter=18):
    """Independent Newton from a cosine of the imaginary mode. No path information."""
    from .ring import kappa_parabolic

    beta = 1.0 / (KB * temperature)
    t_c = omega / (2.0 * np.pi * KB)
    n = 2 * m - 2
    beta_c = beta_c_of(n, omega)
    u0 = cosine_seed(solver.x_s, mode_cart, m, amp)
    info = solver.fixed_beta(u0, beta, max_iter=max_iter)
    rad = _radius(info["u"], solver.x_s, solver.mass)
    if temperature >= t_c or beta < beta_c:
        theta = 0.5 * beta * omega
        mu = -(omega**2) + (2.0 * n / beta * np.sin(np.pi / n)) ** 2
        collapsed = rad < 1e-2 and info["hist"][-1]["gradient"] < 1e-8
        kap = kappa_parabolic(beta, omega) if theta < np.pi else float("nan")
        return {
            "T": temperature,
            "N": n,
            "m": m,
            "branch": "saddle",
            "converged": bool(
                collapsed
                and solver.saddle["gradient"] < GRAD_TOL
                and mu > 0
                and np.isfinite(kap)
            ),
            "gradient": float(info["hist"][-1]["gradient"]),
            "radius": rad,
            "kappa": kap if collapsed else None,
        }
    cert = solver.certify(info) if info["converged"] else None
    ok = bool(cert and cert["certificate"]["native_rate_computed"] and rad > 1e-3)
    return {
        "T": temperature,
        "N": n,
        "m": m,
        "branch": "instanton",
        "converged": ok,
        "gradient": None if cert is None else cert["gradient"],
        "radius": rad,
        "kappa": None if cert is None else cert["kappa"],
        "phase_eigenvalue": None if cert is None else cert["phase_eigenvalue"],
    }


def run_temperature_curve(
    solver,
    omega,
    mode_cart,
    temperatures,
    tol_log=1e-2,
    max_n=400,
    calibrate=True,
    log=print,
):
    """Certified kappa at each requested temperature, one continued path."""
    temperatures = [float(t) for t in temperatures]
    t_c = omega / (2.0 * np.pi * KB)
    # Start just below the crossover, where the orbit is small and smooth.
    m = m_from_n(n_required(1.0 / (KB * (0.97 * t_c)), omega, 0.0, tol_log))
    log(f"branch switch m={m} N={2 * m - 2} Tc={t_c:.6f}")
    state, cert, meta = branch_switch(solver, omega, mode_cart, m, log=log)
    if state is None:
        raise RuntimeError("branch switch did not find the instanton")
    # Calibrate c2 and adopt the finer ring when the even-in-1/N tail asks for it.
    if calibrate:
        tuned = solver.retune_n(state["u"], state["beta"], tol_log)
        c2 = 0.0 if tuned is None else tuned["c2"]
    else:
        tuned = None
        c2 = 0.0
    if tuned is not None:
        state = tuned["state"]
        log(f"c2 {c2:.6e} N {state['u'].shape[0] * 2 - 2}")
    n_need = min(max_n, n_required(state["beta"], omega, c2, tol_log))
    if (2 * state["u"].shape[0] - 2) < n_need:
        m2 = m_from_n(n_need)
        log(f"upsample to m={m2} because N_required={n_need:.1f}")
        u2 = fourier_resample(state["u"], m2)
        state = solver.fixed_beta(u2, state["beta"], max_iter=12)
        if not state["converged"]:
            raise RuntimeError("upsample did not converge")
    points = []
    below = sorted([t for t in temperatures if t < t_c])
    above = sorted([t for t in temperatures if t >= t_c])
    # Cool from the switch temperature down to the coldest target.
    order = sorted(below, reverse=True)
    for t in order:
        beta_goal = 1.0 / (KB * t)
        # Raise N before the step if pinning or the 1/N^2 law asks for it.
        n_need = min(max_n, n_required(beta_goal, omega, c2, tol_log))
        m_now = state["u"].shape[0]
        if 2 * m_now - 2 < n_need:
            m2 = m_from_n(n_need)
            log(f"refine N {2 * m_now - 2} -> {2 * m2 - 2} at target {t}")
            state = solver.fixed_beta(
                fourier_resample(state["u"], m2), state["beta"], max_iter=12
            )
            if not state["converged"]:
                raise RuntimeError(f"refinement failed approaching {t}")
        log(f"continue to {t} K")
        state = march(solver, state, beta_goal, log=log)
        if not state["converged"]:
            # One more refinement and a fixed-beta retry from the cosine-rescaled orbit.
            m2 = m_from_n(min(max_n, max(n_need * 1.5, 2 * state["u"].shape[0] - 2)))
            log(f"retry {t} K at m={m2}")
            state = solver.fixed_beta(
                fourier_resample(state["u"], m2), beta_goal, max_iter=16
            )
        cert = solver.certify(state)
        # Phase cut failed: the pinning width was optimistic. Double and retry.
        tries = 0
        while not cert["certificate"]["native_rate_computed"] and tries < 3:
            tries += 1
            m2 = min(
                m_from_n(max_n), state["u"].shape[0] + max(4, state["u"].shape[0] // 2)
            )
            if m2 <= state["u"].shape[0]:
                break
            log(f"certificate false at {t} K ({cert['certificate']}), m -> {m2}")
            state = solver.fixed_beta(
                fourier_resample(state["u"], m2), beta_goal, max_iter=14
            )
            cert = solver.certify(state) if state["converged"] else cert
        cert["branch"] = "instanton"
        cert["calls"] = solver.pes.snapshot()
        points.append(cert)
        log(
            f"  T {t} kappa {cert['kappa']} grad {cert['gradient']} cert {cert['certificate']['native_rate_computed']}"
        )
    for t in above:
        beta = 1.0 / (KB * t)
        n = 2 * m_from_n(n_required(beta, omega, 0.0, tol_log)) - 2
        # The collapsed ring is an exact stationary point of every bead count.
        # Re-evaluate the saddle gradient once (already known) and score kappa_PB.
        theta = 0.5 * beta * omega
        kap = kappa_parabolic(beta, omega)
        mu = -(omega**2) + (2.0 * n / beta * np.sin(np.pi / n)) ** 2
        above_cert = bool(
            solver.saddle["gradient"] < GRAD_TOL
            and solver.saddle["n_imag"] == 1
            and mu > 0.0
            and np.isfinite(kap)
            and theta < np.pi
        )
        points.append(
            {
                "T": t,
                "beta": beta,
                "kappa": kap,
                "log_kappa": float(np.log(kap)) if kap > 0 else None,
                "gradient": solver.saddle["gradient"],
                "branch": "saddle",
                "N": n,
                "m": n // 2 + 1,
                "radius": 0.0,
                "phase_eigenvalue": None,
                "mu_mode1": mu,
                "theta": theta,
                "certificate": {
                    "native_rate_computed": above_cert,
                    "saddle_branch": True,
                },
                "calls": solver.pes.snapshot(),
            }
        )
        log(f"  T {t} saddle kappa {kap} mu1 {mu:.3e} cert {above_cert}")
    returned = {
        "Tc": t_c,
        "omega": omega,
        "c2": c2,
        "switch": meta,
        "points": points,
    }
    try:
        returned["final_u"] = state["u"]
        returned["final_beta"] = float(state["beta"])
    except UnboundLocalError:
        pass
    return returned


def prepare_saddle(pes, x0, mass, expect_rank, log=print):
    """Mode-following polish of an index-1 saddle. x0 is one geometry (d,)."""
    x = np.asarray(x0, float).copy()
    mass = np.asarray(mass, float)
    inv = 1.0 / np.sqrt(mass)
    for it in range(25):
        e, g, h = pes.eval(x[None, :], hessian=True)
        e, g, h = float(e[0]), g[0], h[0]
        gmax = float(np.max(np.abs(g * inv)))
        log(f"  saddle {it} grad {gmax:.3e} E {e:.8f}")
        if gmax < GRAD_TOL:
            break
        hw = h / np.sqrt(np.outer(mass, mass))
        hw = 0.5 * (hw + hw.T)
        w, v = np.linalg.eigh(hw)
        # Step up along the most negative mode and down along the rest.
        gm = g * inv
        coeff = np.zeros_like(w)
        for i, lam in enumerate(w):
            shift = (
                lam if abs(lam) > 1e-12 else 1e-12 * np.sign(lam if lam != 0 else 1.0)
            )
            coeff[i] = -(gm @ v[:, i]) / shift
        step = (v @ coeff) * inv
        peak = float(np.max(np.abs(step)))
        if peak > 0.1:
            step *= 0.1 / peak
        x = x + step
    e, g, h = pes.eval(x[None, :], hessian=True)
    vib, log_i, rank = saddle_spectrum(x, h[0], mass)
    omega = float(np.sqrt(-vib[0]))
    hw = h[0] / np.sqrt(np.outer(mass, mass))
    w, v = np.linalg.eigh(0.5 * (hw + hw.T))
    mode = v[:, 0]
    mode_cart = mode / np.sqrt(mass)
    gmax = float(np.max(np.abs(g[0] / np.sqrt(mass))))
    return {
        "x": x,
        "energy": float(e[0]),
        "hess": h[0],
        "gradient": gmax,
        "vib": vib,
        "log_i": log_i,
        "rank": rank,
        "omega": omega,
        "n_imag": int(np.sum(vib < -1e-8)),
        "mode_cart": mode_cart,
        "expect_rank": expect_rank,
        "frequency_cm": float(
            np.sign(vib[0])
            * np.sqrt(abs(vib[0]))
            / (2.0 * np.pi * 2.99792458e10 * 2.4188843e-17)
        ),
    }
