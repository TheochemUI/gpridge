# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13,<2"]
# ///
"""The continuation bandit's posterior and Brent's cycle detector.

Whether to restore the retained climb or continue from the relaxed band
is a two-armed bandit with real rewards, the relative decrease of the
measured climbing force after the choice. Each arm's rewards are taken
as normal with unknown mean mu and variance s2 under the Jeffreys prior
p(mu, s2) ~ 1/s2; the marginal posterior of mu after n rewards with mean
xbar and sample variance v is Student's t with n - 1 degrees of freedom,
location xbar and scale sqrt(v / n). Thompson sampling draws one mu per
arm from that posterior and pulls the larger draw. This script derives
the t marginal by integrating out s2 and checks the location and scale.

Brent's cycle detection moves the anchor to the current iterate at every
power of two accepted steps; an iterate that returns to the anchor closes
a cycle. With tail length mu and cycle length lam the cycle is found
within the first power of two at or above max(mu, lam) plus lam steps,
so a limit cycle of the non-conservative band force ends the inner loop
with no iteration budget. A quasi-cycle that never returns exactly is
caught by the same doubling windows through progress: the relaxation
force's running minimum must improve within each window, judged only once
a window is at least the stepper's L-BFGS memory, the horizon over which
its quasi-Newton model is built.
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main() -> None:
    mu, xbar = sp.symbols("mu xbar", real=True)
    n = sp.Integer(4)
    v, s2 = sp.symbols("v s2", positive=True)
    # Normal likelihood of n samples with mean xbar and sample variance v
    # (sum of squares n v about xbar plus n (xbar - mu)^2), times the
    # Jeffreys prior 1 / s2.
    # The exponent's numerator q = (n - 1) v + n (mu - xbar)^2 is positive;
    # integrating s2 out of s2^(-n/2 - 1) exp(-q / (2 s2)) leaves q^(-n/2).
    q = sp.symbols("q", positive=True)
    integrated = sp.integrate(
        s2 ** (-n / 2 - 1) * sp.exp(-q / (2 * s2)), (s2, 0, sp.oo)
    )
    assert sp.simplify(integrated / q ** (-n / 2)).free_symbols == set()
    posterior_kernel = ((n - 1) * v + n * (mu - xbar) ** 2) ** (-n / 2)
    # Student t kernel with nu = n - 1: (1 + (mu - xbar)^2 / (nu scale^2))^(-(nu + 1) / 2)
    nu = n - 1
    scale_sq = v / n
    t_kernel = (1 + (mu - xbar) ** 2 / (nu * scale_sq)) ** (-(nu + 1) / 2)
    ratio = sp.simplify(posterior_kernel / t_kernel)
    assert ratio.free_symbols <= {v}, ratio  # no dependence on mu: same shape
    # Detection bound of Brent's schedule on an explicit orbit: tail 3, cycle 5.
    tail, cycle = 3, 5

    def state(k):
        return k if k < tail else tail + (k - tail) % cycle

    anchor_k, power, found = 0, 1, None
    for k in range(1, 64):
        if state(k) == state(anchor_k) and k > anchor_k:
            found = k
            break
        if k - anchor_k >= power:
            anchor_k, power = k, power * 2
    assert found is not None and found <= 2 * max(tail, cycle) + cycle
    print("continuation bandit posterior and cycle detection verified")


if __name__ == "__main__":
    main()
