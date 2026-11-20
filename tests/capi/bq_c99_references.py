# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.
"""Independent mpmath references for tests/capi/CapiC99BqTest.c.

Run `python3 tests/capi/bq_c99_references.py` to print every constant the C
test embeds. The model is a zero-mean Gaussian process with the squared
exponential kernel k(x, y) = s2 exp(-(x - y)^2 / (2 l^2)), Fixed
hyperparameters, a diagonal of noise + s2 * jitter, and the integral over a box.
Nothing here calls the library.
"""
import mpmath as mp

mp.mp.dps = 40

S2 = mp.mpf(2)
LS = mp.mpf("0.5")
JITTER = mp.mpf("1e-12")


def kern(x, y, s2=S2, ls=LS):
    return s2 * mp.exp(-((x - y) ** 2) / (2 * ls**2))


def kernel_mean(x, lo, hi, s2=S2, ls=LS):
    return mp.quad(lambda t: kern(t, x, s2, ls), [lo, x, hi] if lo < x < hi else [lo, hi])


def double_integral(lo1, hi1, lo2, hi2, s2=S2, ls=LS):
    return mp.quad(lambda a: mp.quad(lambda b: kern(a, b, s2, ls), [lo2, hi2]), [lo1, hi1])


def gram(xs, noise, s2=S2, ls=LS):
    n = len(xs)
    k = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            k[i, j] = kern(xs[i], xs[j], s2, ls)
        k[i, i] += noise[i] + s2 * JITTER
    return k


def vec(values):
    v = mp.matrix(len(values), 1)
    for i, value in enumerate(values):
        v[i] = value
    return v


class Posterior:
    def __init__(self, xs, ys, noise, s2=S2, ls=LS):
        self.xs, self.ys, self.noise, self.s2, self.ls = xs, ys, noise, s2, ls
        self.k = gram(xs, noise, s2, ls)
        self.inv = self.k**-1
        self.alpha = self.inv * vec(ys)

    def predict(self, q):
        kq = vec([kern(q, x, self.s2, self.ls) for x in self.xs])
        mean = (kq.T * self.alpha)[0]
        var = kern(q, q, self.s2, self.ls) - (kq.T * self.inv * kq)[0]
        return mean, var

    def z(self, lo, hi):
        return vec([kernel_mean(x, lo, hi, self.s2, self.ls) for x in self.xs])

    def integral(self, lo, hi):
        z = self.z(lo, hi)
        mean = (z.T * self.alpha)[0]
        var = double_integral(lo, hi, lo, hi, self.s2, self.ls) - (z.T * self.inv * z)[0]
        return mean, var

    def cumulative(self, lo, limits):
        zs = [self.z(lo, u) for u in limits]
        means = [(z.T * self.alpha)[0] for z in zs]
        cov = mp.matrix(len(limits), len(limits))
        for i, ui in enumerate(limits):
            for j, uj in enumerate(limits):
                cov[i, j] = double_integral(lo, ui, lo, uj, self.s2, self.ls) - (
                    zs[i].T * self.inv * zs[j]
                )[0]
        return means, cov

    def reduction(self, lo, hi, xc, noise_c):
        kc = vec([kern(xc, x, self.s2, self.ls) for x in self.xs])
        cov_ic = kernel_mean(xc, lo, hi, self.s2, self.ls) - (self.z(lo, hi).T * self.inv * kc)[0]
        var_c = kern(xc, xc, self.s2, self.ls) - (kc.T * self.inv * kc)[0]
        return cov_ic**2 / (var_c + noise_c + self.s2 * JITTER)

    def loo(self, probability):
        n = len(self.xs)
        z = []
        lpd = []
        for i in range(n):
            precision = self.inv[i, i]
            score = self.alpha[i] / mp.sqrt(precision)
            z.append(score)
            variance = 1 / precision
            lpd.append(-mp.log(2 * mp.pi * variance) / 2 - score**2 / 2)
        quantile = mp.sqrt(2) * mp.erfinv(probability)
        rms = mp.sqrt(sum(s**2 for s in z) / n)
        return {
            "z": z,
            "mean": sum(z) / n,
            "rms": rms,
            "coverage": mp.mpf(sum(1 for s in z if abs(s) <= quantile)) / n,
            "calibrated_coverage": mp.mpf(sum(1 for s in z if abs(s) / rms <= quantile)) / n,
            "lpd": sum(lpd) / n,
        }

    def objective(self):
        n = len(self.xs)
        sign, logdet = 1, mp.log(mp.det(self.k))
        quad = (vec(self.ys).T * self.alpha)[0]
        return (n * mp.log(2 * mp.pi) + logdet + quad) / 2, logdet, quad


def fmt(value):
    return mp.nstr(value, 17)


def greedy_batch(xs, ys, noise, cand, cnoise, size, s2=S2, ls=LS):
    """Greedy batch on unscaled reductions, each step conditioned on the
    candidates chosen before it."""
    chosen, steps = [], []
    cur_x, cur_y, cur_n = list(xs), list(ys), list(noise)
    for _ in range(size):
        post = Posterior(cur_x, cur_y, cur_n, s2, ls)
        reds = [post.reduction(0, 1, c, cnoise) for c in cand]
        best = max(range(len(cand)), key=lambda i: reds[i])
        chosen.append(best)
        steps.append(reds[best])
        cur_x.append(cand[best])
        cur_y.append(mp.mpf(0))
        cur_n.append(cnoise)
    return chosen, steps


def gauss_legendre(count):
    def legendre_and_derivative(x):
        previous, current = mp.mpf(1), x
        for order in range(2, count + 1):
            previous, current = current, ((2 * order - 1) * x * current - (order - 1) * previous) / order
        return current, count * (x * current - previous) / (x * x - 1)

    nodes, weights = [], []
    for index in range(1, count + 1):
        x = mp.cos(mp.pi * (index - mp.mpf("0.25")) / (count + mp.mpf("0.5")))
        for _ in range(100):
            value, derivative = legendre_and_derivative(x)
            step = value / derivative
            x -= step
            if abs(step) < mp.mpf(10) ** (-mp.mp.dps + 5):
                break
        _, derivative = legendre_and_derivative(x)
        nodes.append(x)
        weights.append(2 / ((1 - x * x) * derivative**2))
    return nodes, weights


def flat_likelihood_lengthscale(anchor, shortest, longest, count=15, nu=4, s2=1):
    """Posterior-mean length scale of the Marginalized Gauss-Legendre rule
    when the likelihood does not depend on the length scale: the log-t prior
    on log(l / anchor), integrated over [shortest, longest] in log space."""
    lo, hi = mp.log(shortest / anchor), mp.log(longest / anchor)
    nodes, weights = gauss_legendre(count)
    total = scaled = mp.mpf(0)
    for x, w in zip(nodes, weights):
        t = ((hi - lo) * x + hi + lo) / 2
        density = w * (1 + t * t / (nu * s2)) ** (-(nu + 1) / mp.mpf(2))
        total += density
        scaled += density * anchor * mp.exp(t)
    return scaled / total


def main():
    one = Posterior([mp.mpf("0.3")], [mp.mpf("1.5")], [mp.mpf(0)])
    print("single kernel_mean", fmt(one.z(0, 1)[0]), "double", fmt(double_integral(0, 1, 0, 1)))
    print("single integral", [fmt(v) for v in one.integral(0, 1)])

    xs = [mp.mpf(v) for v in ("0", "0.25", "0.5", "0.75", "1")]
    ys = [mp.mpf(v) for v in ("-0.6", "-0.1", "0.4", "0.9", "1.4")]
    noise = [mp.mpf(v) for v in ("1e-3", "2e-3", "3e-3", "2e-3", "1e-3")]
    five = Posterior(xs, ys, noise)
    mean, var = five.integral(0, 1)
    print("five integral", fmt(mean), fmt(var))
    for q in ("0.1", "0.6"):
        m, v = five.predict(mp.mpf(q))
        print("five predict", q, fmt(m), fmt(v))
    limits = [mp.mpf(v) for v in ("0.25", "0.75", "1")]
    means, cov = five.cumulative(0, limits)
    print("cumulative means", [fmt(m) for m in means])
    print("cumulative cov", [[fmt(cov[i, j]) for j in range(3)] for i in range(3)])
    loo = five.loo(mp.mpf("0.9"))
    print("loo z", [fmt(v) for v in loo["z"]])
    print("loo", {k: fmt(v) for k, v in loo.items() if k != "z"})

    cand = [mp.mpf(v) for v in ("0.15", "0.5", "0.52", "0.95")]
    cnoise = mp.mpf("1e-3")
    red = [five.reduction(0, 1, c, cnoise) for c in cand]
    print("reductions", [fmt(r) for r in red])
    chosen = []
    cur_x, cur_y, cur_n = list(xs), list(ys), list(noise)
    steps = []
    for _ in range(2):
        post = Posterior(cur_x, cur_y, cur_n)
        reds = [post.reduction(0, 1, c, cnoise) for c in cand]
        best = max(range(len(cand)), key=lambda i: reds[i])
        chosen.append(best)
        steps.append(reds[best])
        cur_x.append(cand[best])
        cur_y.append(mp.mpf(0))
        cur_n.append(cnoise)
    print("batch", chosen, [fmt(s) for s in steps])
    zero_noise = [five.reduction(0, 1, c, mp.mpf(0)) for c in cand]
    print("reductions zero candidate noise", [fmt(r) for r in zero_noise])

    # Leave-one-out residuals larger than the fitted variance: the posterior
    # variances, and so the candidate reductions, carry max(1, mean z^2).
    cal_x = [mp.mpf(v) for v in ("0.05", "0.3", "0.55", "0.8")]
    cal_y = [mp.mpf(v) for v in ("1.2", "-0.8", "0.9", "-1.1")]
    cal_noise = [mp.mpf("1e-6")] * 4
    cal_s2, cal_ls = mp.mpf("0.05"), mp.mpf("0.2")
    cal = Posterior(cal_x, cal_y, cal_noise, cal_s2, cal_ls)
    cal_scale = max(1, cal.loo(mp.mpf("0.9"))["rms"] ** 2)
    print("calibrated scale", fmt(cal_scale), "integral variance",
          fmt(cal_scale * cal.integral(0, 1)[1]))
    cal_cand = [mp.mpf(v) for v in ("0.15", "0.45", "0.95")]
    cal_cnoise = mp.mpf("1e-4")
    print("calibrated reductions",
          [fmt(cal_scale * cal.reduction(0, 1, c, cal_cnoise)) for c in cal_cand])
    chosen, steps = greedy_batch(cal_x, cal_y, cal_noise, cal_cand, cal_cnoise,
                                 2, cal_s2, cal_ls)
    print("calibrated batch", chosen, [fmt(cal_scale * s) for s in steps])

    grown = Posterior(xs[:3] + xs[3:], ys, noise)
    print("grown == five", fmt(grown.integral(0, 1)[0] - mean))

    print("objective five", [fmt(v) for v in five.objective()])

    z = five.z(0, 1)
    weights = five.inv * z
    aleatoric = sum(weights[i] ** 2 * noise[i] for i in range(5))
    print("aleatoric", fmt(aleatoric), "epistemic", fmt(var - aleatoric))
    print("explained", fmt((z.T * five.inv * z)[0]), "prior", fmt(double_integral(0, 1, 0, 1)))

    queries = [mp.mpf(v) for v in ("0.3", "0.9", "1.4")]
    print("kernel mean [0,1]", [fmt(kernel_mean(q, 0, 1)) for q in queries])
    print("double integral [0.2,0.7]", fmt(double_integral(mp.mpf("0.2"), mp.mpf("0.7"), mp.mpf("0.2"), mp.mpf("0.7"))))

    variants = {
        "ls0.3": dict(s2=S2, ls=mp.mpf("0.3"), extra=0),
        "ls0.3 s2=3": dict(s2=mp.mpf(3), ls=mp.mpf("0.3"), extra=0),
        "ls0.3 s2=3 extra=0.01": dict(s2=mp.mpf(3), ls=mp.mpf("0.3"), extra=mp.mpf("0.01")),
    }
    for name, kw in variants.items():
        post = Posterior(xs, ys, [n + kw["extra"] for n in noise], kw["s2"], kw["ls"])
        print(name, "integral", [fmt(v) for v in post.integral(0, 1)],
              "predict0.6", [fmt(v) for v in post.predict(mp.mpf("0.6"))])

    reset = Posterior([mp.mpf("0.3")], [mp.mpf("1.5")], [mp.mpf(0)], mp.mpf(3), mp.mpf("0.4"))
    print("reset single predict0.8", [fmt(v) for v in reset.predict(mp.mpf("0.8"))],
          "integral", [fmt(v) for v in reset.integral(0, 1)])

    def objective_at(ls):
        return Posterior(xs, ys, noise, S2, ls).objective()[0]

    best = mp.findroot(lambda t: mp.diff(objective_at, t), mp.mpf("1.3581564542652065"))
    _, logdet, quad = Posterior(xs, ys, noise, S2, best).objective()
    print("ML optimum ls", fmt(best), "objective", fmt(objective_at(best)),
          "logdet", fmt(logdet), "quad", fmt(quad))

    # One observed location: every span is the floor sqrt(eps) = 2^-26, the
    # minimum separation equals it, and the node box is
    # [0.35, 2] * sqrt(eps). The anchor is 1.25 sqrt(eps) in one dimension
    # and sqrt(eps) * rows^(-1/2) in two.
    floor = mp.mpf(2) ** -26
    for name, anchor in (("1d", mp.mpf("1.25") * floor),
                         ("2d one row", floor),
                         ("2d two rows", floor / mp.sqrt(2))):
        print("one location", name, "prior mode", fmt(anchor), "marginalized",
              fmt(flat_likelihood_lengthscale(anchor, mp.mpf("0.35") * floor,
                                              2 * floor)))


if __name__ == "__main__":
    main()
