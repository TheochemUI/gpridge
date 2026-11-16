"""Image count of the Hill fluctuation determinant, by Richardson extrapolation.

The Hill matrix is built from the Fourier coefficients of the mass-weighted
Hessian W(tau), each a trapezoid sum over N images on the periodic orbit.
For a smooth W the sum converges faster than any power of 1/N. A sample that
carries its own error, for example an SCF that stops early at one geometry,
enters with weight 1/N, so ln kappa then converges at first order in 1/N.

The ladder doubles N. Every image of an N-image grid is an image of the
2N-image grid, so a caller that keeps its samples pays only for the finest
rung. Rung k has the plain value L_k and the extrapolated value
R_k = 2 L_k - L_{k-1}, which removes a c/N term. Each carries an estimate:

    plain       abs(L_k - L_{k-1})
    richardson  abs(R_k - R_{k-1})

If the error of a sequence falls by at least half per doubling, the
difference of its last two members bounds the error of the last one. An
estimate is used only once it has itself halved over the last doubling, and
the ladder reports the smaller of the two that qualify. A smooth W is
reported by the plain value, a c/N error by the extrapolated value, whose
error then falls as 1/N^2. A ladder that stops unconverged reports the
extrapolated value with the larger of the two estimates.

The Hill section abs(j) <= M is a second, independent truncation. Its error
depends on W(tau), not on N, and falls faster than any power of 1/M, so a
section that grows as N // 4 costs O((N d)^3) per rung for no accuracy once
it has converged. ``section_ladder`` doubles M on the samples of one rung
until the plain change has halved and is within its tolerance; the section
then stays fixed while N grows.
"""

import math


def start_count(k_cosines):
    """First rung for an orbit of K cosines, cos(2 pi k tau / beta), k < K.

    The images must sample cosine K - 1 below the Nyquist index N / 2, so
    N > 2 (K - 1), and the Hill section with M = N // 4 needs M >= 2, so N >= 8.
    The count is a multiple of four. The turning points tau = 0, beta / 2 and
    the crossings tau = beta / 4, 3 beta / 4 of the cosine orbit are then
    images on every rung, so an error tied to one of them keeps its 1/N weight
    from rung to rung.
    """
    need = max(2 * (int(k_cosines) - 1) + 1, 8)
    return 4 * -(-need // 4)


def section_start(k_cosines):
    """First Hill section of ``section_ladder`` for an orbit of K cosines.

    A section estimate needs three sections, so the largest is four times the
    first. Half the section of the first rung, start_count(K) // 8, is the
    first that the second rung, whose section is at most start_count(K) // 2,
    can bound.
    """
    return max(2, start_count(k_cosines) // 8)


def _order(prev, cur):
    if prev is None or cur is None or prev == 0.0 or cur == 0.0:
        return None
    return math.log2(abs(prev) / abs(cur))


def _qualifies(prev, cur, tol):
    # cur bounds the error once the sequence it measures has halved.
    return cur is not None and prev is not None and cur <= tol and 2.0 * cur <= prev


def _rungs(counts, values):
    rungs = []
    for i, (n, value) in enumerate(zip(counts, values)):
        rung = {
            "fluctuation_samples": n,
            "log_kappa": value,
            "change": None,
            "richardson": None,
            "richardson_change": None,
            "order": None,
            "richardson_order": None,
        }
        if i >= 1:
            rung["change"] = value - values[i - 1]
            rung["richardson"] = 2.0 * value - values[i - 1]
        if i >= 2:
            rung["richardson_change"] = rung["richardson"] - rungs[i - 1]["richardson"]
            rung["order"] = _order(rungs[i - 1]["change"], rung["change"])
        if i >= 3:
            rung["richardson_order"] = _order(
                rungs[i - 1]["richardson_change"], rung["richardson_change"]
            )
        rungs.append(rung)
    return rungs


def _abs(v):
    return None if v is None else abs(v)


def _choose(rungs, tol):
    """(value, estimate, estimator, met) on the last rung."""
    last = rungs[-1]
    prev = rungs[-2] if len(rungs) >= 2 else None
    plain = (
        last["log_kappa"],
        _abs(last["change"]),
        "plain",
        prev is not None
        and _qualifies(_abs(prev["change"]), _abs(last["change"]), tol),
    )
    rich = (
        last["richardson"],
        _abs(last["richardson_change"]),
        "richardson",
        prev is not None
        and _qualifies(
            _abs(prev["richardson_change"]), _abs(last["richardson_change"]), tol
        ),
    )
    met = [c for c in (plain, rich) if c[3]]
    if met:
        return min(met, key=lambda c: c[1])
    # Neither estimate has halved, so neither is a bound; keep the larger.
    known = [c[1] for c in (plain, rich) if c[1] is not None]
    estimate = max(known) if known else None
    if rich[0] is not None:
        return (rich[0], estimate, "richardson", False)
    return (plain[0], estimate, "plain", False)


def richardson_ladder(score, n_start, tol, max_samples=None, stamp=None):
    """Double the image count until ln kappa is known to ``tol``.

    ``score(n)`` returns a dict with ``log_kappa`` for an n-image grid. ``tol``
    is the absolute tolerance on ln kappa, which is the relative tolerance on
    kappa. The ladder stops when an estimate qualifies at ``tol``
    ("tolerance"), when the extrapolated change does not fall over a doubling
    ("stalled": the samples carry an error that is not a power series in
    1/N), when the next rung would exceed ``max_samples`` ("budget"), or when
    ln kappa is not finite ("not finite").

    ``stamp()``, when given, names the state the samples were drawn from, such
    as the fit count of a surrogate. A rung scored under an older stamp is
    scored again before it enters the estimates.
    """
    if not tol > 0.0:
        raise ValueError("tol must be positive")
    n = int(n_start)
    if n < 8 or n % 4:
        raise ValueError("n_start must be a multiple of four, at least 8")
    if max_samples is not None and n * 4 > int(max_samples):
        raise ValueError("max_samples must allow three rungs from n_start")
    counts = []
    scored = []
    stopped = None
    while stopped is None:
        result = score(n)
        mark = stamp() if stamp is not None else None
        for i, old in enumerate(scored):
            if old[0] != mark:
                scored[i] = (mark, score(counts[i]))
        scored.append((mark, result))
        counts.append(n)
        rungs = _rungs(counts, [float(s[1]["log_kappa"]) for s in scored])
        _, _, _, met = _choose(rungs, tol)
        if not math.isfinite(rungs[-1]["log_kappa"]):
            stopped = "not finite"
        elif met:
            stopped = "tolerance"
        elif len(rungs) >= 4 and abs(rungs[-1]["richardson_change"]) >= abs(
            rungs[-2]["richardson_change"]
        ):
            stopped = "stalled"
        elif max_samples is not None and 2 * n > int(max_samples):
            stopped = "budget"
        n *= 2
    value, estimate, estimator, met = _choose(rungs, tol)
    last = rungs[-1]
    return {
        "log_kappa": value,
        "error_estimate": estimate,
        "estimator": estimator,
        "fluctuation_samples": last["fluctuation_samples"],
        "converged": stopped == "tolerance",
        "stopped": stopped,
        "tolerance": float(tol),
        "order": last["order"],
        "richardson_order": last["richardson_order"],
        "unextrapolated_log_kappa": last["log_kappa"],
        "richardson_log_kappa": last["richardson"],
        "rungs": rungs,
        "result": scored[-1][1],
    }


def section_ladder(score, m_start, m_max, tol):
    """Double the Hill section from ``m_start`` until ln kappa is known to ``tol``.

    ``score(m)`` returns a dict with ``log_kappa`` for the section abs(j) <= m on
    fixed samples. The section error has no c/M term to extrapolate, so only
    the plain change is used, under the halving rule of ``richardson_ladder``.
    Sections stay at or below ``m_max``, the N // 4 of the image grid. If none
    qualifies, the result is the section ``m_max``, the section before the
    ladder, with ``converged`` False and no estimate; the image ladder then
    sees its error, since that section grows with N.
    """
    m_start, m_max = int(m_start), int(m_max)
    if not tol > 0.0:
        raise ValueError("tol must be positive")
    if m_start < 2 or m_max < m_start:
        raise ValueError("need 2 <= m_start <= m_max")
    rows = []
    result = None

    def add(m):
        nonlocal result
        result = score(m)
        value = float(result["log_kappa"])
        change = value - rows[-1]["log_kappa"] if rows else None
        rows.append({"modes": m, "log_kappa": value, "change": change})
        return value

    m = m_start
    # Fewer than three sections fit below m_max: nothing could qualify.
    while 4 * m_start <= m_max and m <= m_max:
        value = add(m)
        if not math.isfinite(value):
            break
        if len(rows) >= 3 and _qualifies(
            _abs(rows[-2]["change"]), _abs(rows[-1]["change"]), tol
        ):
            return {
                "log_kappa": value,
                "error_estimate": abs(rows[-1]["change"]),
                "modes": m,
                "converged": True,
                "tolerance": float(tol),
                "sections": rows,
                "result": result,
            }
        m *= 2
    if not rows or rows[-1]["modes"] != m_max:
        add(m_max)
    return {
        "log_kappa": rows[-1]["log_kappa"],
        "error_estimate": None,
        "modes": m_max,
        "converged": False,
        "tolerance": float(tol),
        "sections": rows,
        "result": result,
    }


def fixed_count(score, n):
    """One grid of ``n`` images, the behaviour before the ladder. No estimate."""
    result = score(int(n))
    value = float(result["log_kappa"])
    return {
        "log_kappa": value,
        "error_estimate": None,
        "estimator": None,
        "fluctuation_samples": int(n),
        "converged": None,
        "stopped": "fixed",
        "tolerance": None,
        "order": None,
        "richardson_order": None,
        "unextrapolated_log_kappa": value,
        "richardson_log_kappa": None,
        "rungs": [{"fluctuation_samples": int(n), "log_kappa": value}],
        "result": result,
    }
