// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "ArrowheadEigen.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "SafeMath.h"

namespace gpr::linalg {

namespace {

/// Secular function in a variable shifted to `origin`, one of the poles.
/// Every pole difference is then (d_i - origin) - delta, a subtraction of
/// two quantities that are not nearly equal, which is the point: the
/// unshifted form computes d_i - lambda for a lambda that approaches d_i
/// and loses the digits the eigenvector depends on.
struct Secular {
    const double* d;
    const double* z2;
    int p;
    double alpha;
    double origin;

    double operator()(double delta) const
    {
        double s = alpha - origin - delta;
        for (int i = 0; i < p; ++i) {
            const double den = (d[i] - origin) - delta;
            s -= z2[i] / den;
        }
        return s;
    }

    double derivative(double delta) const
    {
        double s = -1.0;
        for (int i = 0; i < p; ++i) {
            const double den = (d[i] - origin) - delta;
            s -= z2[i] / (den * den);
        }
        return s;
    }
};

/// Root in (lo, hi), measured from `origin`.
///
/// f'(lambda) = -1 - sum z_i^2/(d_i - lambda)^2 is negative everywhere, so
/// f is strictly decreasing between consecutive poles and each bracket
/// holds exactly one root with f positive at the low end and negative at
/// the high end. That is used directly rather than probing an endpoint:
/// evaluating at a pole divides by zero and returns the sign opposite to
/// the limit approached from inside, which inverts the whole search.
///
/// Bisection brackets, then safeguarded Newton finishes. Newton is
/// quadratic here, so a few evaluations reach the last bit where
/// bisection needs one per bit.
double solveShiftedLinear(const Secular& f, double lo, double hi)
{
    double a = lo, b = hi;
    for (int i = 0; i < 6; ++i) {
        const double mid = 0.5 * (a + b);
        const double fm = f(mid);
        if (!std::isfinite(fm)) {
            b = mid;
            continue;
        }
        if (fm > 0.0)
            a = mid;
        else
            b = mid;
    }
    double x = 0.5 * (a + b);
    for (int it = 0; it < 50; ++it) {
        const double fx = f(x);
        if (!std::isfinite(fx)) {
            x = 0.5 * (a + b);
            continue;
        }
        if (fx == 0.0) break;
        if (fx > 0.0)
            a = x;
        else
            b = x;
        const double dfx = f.derivative(x);
        double nx = (std::isfinite(dfx) && dfx != 0.0) ? x - fx / dfx : x;
        if (!(nx > a && nx < b) || !std::isfinite(nx)) nx = 0.5 * (a + b);
        const double step = std::abs(nx - x);
        x = nx;
        if (step <= 4.0 * std::numeric_limits<double>::epsilon() *
                        std::max(1.0, std::abs(x)))
            break;
        if (b - a <= 4.0 * std::numeric_limits<double>::epsilon() *
                         std::max(1.0, std::abs(x)))
            break;
    }
    return x;
}

// |f(delta)| against the sum of absolute secular terms. A root the linear
// search actually converged has a residual of a few units in the last place
// of that sum; a bracket that never reached the root does not.
bool secularRootOk(const Secular& f, double delta, double lo, double hi)
{
    if (!(delta > lo && delta < hi) || !std::isfinite(delta)) return false;
    const double value = f(delta);
    if (!std::isfinite(value)) return false;
    double scale = std::abs(f.alpha - f.origin - delta);
    for (int i = 0; i < f.p; ++i) {
        const double den = (f.d[i] - f.origin) - delta;
        if (!(den != 0.0) || !std::isfinite(den)) return false;
        const double term = f.z2[i] / den;
        if (!std::isfinite(term)) return false;
        scale += std::abs(term);
    }
    return std::abs(value) <= 1e-9 * std::max(1.0, scale);
}

// One Newton step of the local model
//   (alpha - origin - sum_{i != pole} z_i^2/(d_i - origin)) - delta
//     - z_pole^2 / (-delta) = 0,
// solved as a quadratic so a root that sits many orders of magnitude closer
// to its pole than the Gershgorin bracket is still the starting point.
double quadraticDelta(const Secular& f, bool positive)
{
    int pole = -1;
    for (int i = 0; i < f.p; ++i)
        if (f.d[i] == f.origin) {
            pole = i;
            break;
        }
    double rest = f.alpha - f.origin;
    for (int i = 0; i < f.p; ++i) {
        if (i == pole) continue;
        const double den = f.d[i] - f.origin;
        if (!(den != 0.0) || !std::isfinite(den)) continue;
        rest -= f.z2[i] / den;
    }
    const double z2 = pole >= 0 ? f.z2[pole] : 0.0;
    if (!(z2 >= 0.0) || !std::isfinite(z2) || !std::isfinite(rest))
        return std::numeric_limits<double>::quiet_NaN();
    const double disc = std::hypot(rest, 2.0 * std::sqrt(z2));
    if (!std::isfinite(disc)) return std::numeric_limits<double>::quiet_NaN();
    if (rest >= 0.0) {
        const double pos = 0.5 * (rest + disc);
        if (positive) return pos;
        return pos == 0.0 ? 0.0 : -z2 / pos;
    }
    const double neg = 0.5 * (rest - disc);
    if (!positive) return neg;
    return neg == 0.0 ? 0.0 : -z2 / neg;
}

double bracketMid(double a, double b)
{
    if (!(a < b)) return a;
    if (a < 0.0 && b <= 0.0) {
        const double mid =
            -std::sqrt(std::max(-a, 0.0) *
                       std::max(-b, std::numeric_limits<double>::min()));
        if (mid > a && mid < b) return mid;
    } else if (a >= 0.0 && b > 0.0) {
        const double mid = std::sqrt(std::max(a, 0.0) * b);
        if (mid > a && mid < b) return mid;
    }
    const double mid = 0.5 * (a + b);
    if (mid > a && mid < b) return mid;
    return std::nextafter(a, b);
}

double polishShifted(const Secular& f, double lo, double hi, double x)
{
    if (!(x > lo && x < hi) || !std::isfinite(x)) x = bracketMid(lo, hi);
    double a = lo, b = hi;
    for (int it = 0; it < 80; ++it) {
        const double fx = f(x);
        if (!std::isfinite(fx)) {
            x = bracketMid(a, b);
            continue;
        }
        if (fx == 0.0) return x;
        if (fx > 0.0)
            a = x;
        else
            b = x;
        const double dfx = f.derivative(x);
        double nx = (std::isfinite(dfx) && dfx != 0.0) ? x - fx / dfx : x;
        if (!(nx > a && nx < b) || !std::isfinite(nx)) nx = bracketMid(a, b);
        const double step = std::abs(nx - x);
        x = nx;
        if (step <= 4.0 * std::numeric_limits<double>::epsilon() *
                        std::max(1.0, std::abs(x)))
            break;
        if (b - a <= 4.0 * std::numeric_limits<double>::epsilon() *
                         std::max(1.0, std::abs(x)))
            break;
    }
    return x;
}

double solveShifted(const Secular& f, double lo, double hi)
{
    const double linear = solveShiftedLinear(f, lo, hi);
    if (secularRootOk(f, linear, lo, hi)) return linear;
    const bool positive = !(hi <= 0.0);
    double guess = quadraticDelta(f, positive);
    if (!(guess > lo && guess < hi) || !std::isfinite(guess))
        guess = bracketMid(lo, hi);
    const double polished = polishShifted(f, lo, hi, guess);
    if (secularRootOk(f, polished, lo, hi)) return polished;
    double a = lo, b = hi, x = polished;
    for (int i = 0; i < 256 && a < b; ++i) {
        const double mid = bracketMid(a, b);
        const double fm = f(mid);
        if (!std::isfinite(fm)) {
            if (!(mid > a && mid < b)) break;
            b = mid;
            continue;
        }
        if (fm > 0.0)
            a = mid;
        else
            b = mid;
        x = mid;
        if (secularRootOk(f, x, lo, hi)) return x;
    }
    return x;
}

}  // namespace

bool arrowheadEigenRankOne(const Eigen::VectorXd& d_in,
                           const Eigen::VectorXd& z_in, double alpha,
                           Eigen::VectorXd& evals_asc, Eigen::MatrixXd& evecs)
{
    const Eigen::Index p = d_in.size();
    if (z_in.size() != p || p < 0) return false;
    const Eigen::Index n = p + 1;
    if (!std::isfinite(alpha) || !d_in.allFinite() || !z_in.allFinite())
        return false;

    if (p == 0) {
        evals_asc.resize(1);
        evals_asc(0) = alpha;
        evecs = Eigen::MatrixXd::Identity(1, 1);
        return true;
    }

    // Ascending diagonal; the interlacing the root search relies on is
    // stated for sorted poles.
    std::vector<Eigen::Index> perm(static_cast<std::size_t>(p));
    std::iota(perm.begin(), perm.end(), Eigen::Index{0});
    std::sort(perm.begin(), perm.end(), [&](Eigen::Index a, Eigen::Index b) {
        return d_in(a) < d_in(b);
    });
    Eigen::VectorXd d(p), z(p);
    for (Eigen::Index i = 0; i < p; ++i) {
        d(i) = d_in(perm[static_cast<std::size_t>(i)]);
        z(i) = z_in(perm[static_cast<std::size_t>(i)]);
    }

    const double scale =
        std::max({d.cwiseAbs().maxCoeff(), z.cwiseAbs().maxCoeff(),
                  std::abs(alpha), 1.0});
    const double eps = std::numeric_limits<double>::epsilon();
    // Coupling is judged against the overall scale, but a gap between two
    // diagonal entries is judged against those entries. These spectra span
    // eight decades: one absolute gap tolerance either deflates everything
    // at the small end or nothing at the large end.
    const double z_tol = 8.0 * eps * scale;
    const auto close = [&](double x, double y) {
        return std::abs(x - y) <=
               8.0 * eps * std::max({std::abs(x), std::abs(y), 1e-300});
    };

    // Deflation. A negligible coupling entry leaves its diagonal entry an
    // eigenvalue outright, and two diagonal entries closer than tol are
    // rotated so one coupling entry vanishes and joins that case. Without
    // this the secular equation has a zero-width bracket and the
    // eigenvectors it produces are not orthogonal.
    std::vector<Eigen::Index> keep;
    std::vector<std::pair<Eigen::Index, double>> deflated;  // index, eigenvalue
    std::vector<std::array<Eigen::Index, 2>> rotations;
    std::vector<double> rot_c, rot_s;
    for (Eigen::Index i = 0; i < p; ++i) {
        if (std::abs(z(i)) <= z_tol) {
            deflated.emplace_back(i, d(i));
            continue;
        }
        if (!keep.empty()) {
            const Eigen::Index j = keep.back();
            if (close(d(i), d(j))) {
                // Rotate (j, i) so the coupling concentrates on one of
                // them; the other deflates at the shared diagonal value.
                const auto gvn = gpr::safemath::safeGivens(z(j), z(i));
                rotations.push_back({j, i});
                rot_c.push_back(gvn.c);
                rot_s.push_back(gvn.s);
                z(j) = gvn.r;
                z(i) = 0.0;
                deflated.emplace_back(i, d(i));
                continue;
            }
        }
        keep.push_back(i);
    }

    const auto m = static_cast<Eigen::Index>(keep.size());
    Eigen::VectorXd dk(m), zk(m), z2k(m);
    for (Eigen::Index i = 0; i < m; ++i) {
        dk(i) = d(keep[static_cast<std::size_t>(i)]);
        zk(i) = z(keep[static_cast<std::size_t>(i)]);
    }
    // z^2 of a finite coupling can overflow. Scale the kept secular problem,
    // and the eigenvalues already deflated, by one power of two and undo it
    // on the way out. Powers of two leave the deflation tests unchanged.
    int rescale = 0;
    {
        double zpeak = 0.0;
        for (Eigen::Index i = 0; i < m; ++i)
            zpeak = std::max(zpeak, std::abs(zk(i)));
        const double limit = std::sqrt(
            std::numeric_limits<double>::max() /
            std::max(1.0, static_cast<double>(std::max(m, Eigen::Index{1}))));
        if (std::isfinite(zpeak) && zpeak > limit) {
            int zexp = 0, lexp = 0;
            std::frexp(zpeak, &zexp);
            std::frexp(limit, &lexp);
            rescale = std::max(0, zexp - lexp + 2);
            const double s = std::ldexp(1.0, -rescale);
            for (Eigen::Index i = 0; i < m; ++i) {
                dk(i) *= s;
                zk(i) *= s;
            }
            for (auto& entry: deflated)
                entry.second *= s;
            alpha *= s;
        }
    }
    for (Eigen::Index i = 0; i < m; ++i)
        z2k(i) = zk(i) * zk(i);

    // Roots. Interlacing for an arrowhead is
    //   lam_0 <= d_0 <= lam_1 <= d_1 <= ... <= d_{m-1} <= lam_m,
    // so there is one below the first pole, one in each gap, and one above
    // the last: m + 1 in total.
    //
    // Each root is KEPT as the pole it was shifted from plus its offset,
    // never as a reconstructed absolute value. Everything downstream needs
    // differences lam_j - d_i, and forming those by subtracting a
    // reconstructed eigenvalue from a nearby pole throws away exactly the
    // digits the eigenvector depends on. Written as
    // (d_{origin(j)} - d_i) + delta_j the cancellation happens between two
    // input poles instead, which is as good as the data allows.
    std::vector<Eigen::Index> root_org(static_cast<std::size_t>(m + 1));
    Eigen::VectorXd root_del(m + 1);
    // Every coupling deflated: the secular matrix is the 1x1 [alpha].
    // maxCoeff and dk(0) on the empty kept set are out of bounds.
    if (m > 0) {
        Secular f{dk.data(), z2k.data(), static_cast<int>(m), alpha, 0.0};
        const double zsum = z2k.sum();
        const double span =
            std::abs(alpha) + zsum + dk.cwiseAbs().maxCoeff() + 1.0;
        // An infinite bracket makes the shifted solve return an infinity.
        // Reject it before any output is written.
        if (!std::isfinite(span)) return false;
        {
            Secular fs = f;
            fs.origin = dk(0);
            root_org[0] = 0;
            root_del(0) = solveShifted(fs, -span, 0.0);
        }
        for (Eigen::Index k = 0; k + 1 < m; ++k) {
            Secular fs = f;
            fs.origin = dk(k);
            root_org[static_cast<std::size_t>(k + 1)] = k;
            root_del(k + 1) = solveShifted(fs, 0.0, dk(k + 1) - dk(k));
        }
        {
            Secular fs = f;
            fs.origin = dk(m - 1);
            root_org[static_cast<std::size_t>(m)] = m - 1;
            root_del(m) = solveShifted(fs, 0.0, span);
        }
    }

    /// lam_j - d_i, from shifts rather than from reconstructed values.
    const auto lam_minus_d = [&](Eigen::Index j, Eigen::Index i) {
        return (dk(root_org[static_cast<std::size_t>(j)]) - dk(i)) +
               root_del(j);
    };

    Eigen::VectorXd lam(m + 1);
    if (m == 0) {
        lam(0) = alpha;
    } else {
        for (Eigen::Index j = 0; j <= m; ++j)
            lam(j) = dk(root_org[static_cast<std::size_t>(j)]) + root_del(j);
    }

    // Lowner reconstruction: the coupling that makes the COMPUTED
    // eigenvalues exact. Eigenvectors built from this are orthogonal to
    // working precision; built from the original coupling they are not,
    // once eigenvalues cluster.
    Eigen::VectorXd zhat(m);
    for (Eigen::Index i = 0; i < m; ++i) {
        // zhat_i^2 = -prod_j (lam_j - d_i) / prod_{j != i} (d_j - d_i),
        // as paired ratios so nothing over- or underflows across eight
        // decades, and with every numerator taken from the shifts.
        double acc = -lam_minus_d(i, i) * lam_minus_d(m, i);
        for (Eigen::Index j = 0; j < m; ++j) {
            if (j == i) continue;
            const double den = dk(j) - dk(i);
            if (den == 0.0) {
                acc = 0.0;
                break;
            }
            acc *= lam_minus_d(j, i) / den;
        }
        zhat(i) = std::sqrt(std::max(acc, 0.0));
        if (zk(i) < 0.0) zhat(i) = -zhat(i);
    }

    Eigen::MatrixXd Vk(m + 1, m + 1);
    if (m == 0) {
        Vk(0, 0) = 1.0;
    }
    for (Eigen::Index j = 0; j <= m && m > 0; ++j) {
        Eigen::VectorXd x(m + 1);
        // d_i - lam_j through the shift, for the same reason as above:
        // this denominator is what the eigenvector is made of, and it is
        // smallest exactly where subtracting reconstructed values is worst.
        for (Eigen::Index i = 0; i < m; ++i)
            x(i) = -zhat(i) / lam_minus_d(j, i);
        x(m) = -1.0;
        Vk.col(j) = x.normalized();
    }

    // Reassemble: deflated directions are unit vectors at their own
    // diagonal value, then the rotations are undone, then the sort is.
    // A zero denominator or an overflow is non-finite. Leave the caller's
    // outputs untouched so the dense fallback still has them.
    if (!lam.allFinite() || !zhat.allFinite() || !Vk.allFinite()) return false;
    evals_asc.resize(n);
    evecs = Eigen::MatrixXd::Zero(n, n);
    Eigen::Index col = 0;
    for (Eigen::Index j = 0; j <= m; ++j) {
        for (Eigen::Index i = 0; i < m; ++i)
            evecs(keep[static_cast<std::size_t>(i)], col) = Vk(i, j);
        evecs(p, col) = Vk(m, j);
        evals_asc(col) = lam(j);
        ++col;
    }
    for (const auto& [idx, val]: deflated) {
        evecs(idx, col) = 1.0;
        evals_asc(col) = val;
        ++col;
    }
    for (Eigen::Index r = static_cast<Eigen::Index>(rotations.size()) - 1;
         r >= 0; --r) {
        const Eigen::Index j = rotations[static_cast<std::size_t>(r)][0];
        const Eigen::Index i = rotations[static_cast<std::size_t>(r)][1];
        const double c = rot_c[static_cast<std::size_t>(r)];
        const double s = rot_s[static_cast<std::size_t>(r)];
        for (Eigen::Index k = 0; k < n; ++k) {
            const double vj = evecs(j, k), vi = evecs(i, k);
            evecs(j, k) = c * vj - s * vi;
            evecs(i, k) = s * vj + c * vi;
        }
    }
    // Undo the diagonal sort on the leading block.
    Eigen::MatrixXd out = Eigen::MatrixXd::Zero(n, n);
    for (Eigen::Index i = 0; i < p; ++i)
        out.row(perm[static_cast<std::size_t>(i)]) = evecs.row(i);
    out.row(p) = evecs.row(p);
    evecs = out;

    // Ascending order, which every caller assumes.
    std::vector<Eigen::Index> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), Eigen::Index{0});
    std::sort(order.begin(), order.end(), [&](Eigen::Index a, Eigen::Index b) {
        return evals_asc(a) < evals_asc(b);
    });
    Eigen::VectorXd ev_sorted(n);
    Eigen::MatrixXd V_sorted(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        ev_sorted(i) = evals_asc(order[static_cast<std::size_t>(i)]);
        V_sorted.col(i) = evecs.col(order[static_cast<std::size_t>(i)]);
    }
    evals_asc = ev_sorted;
    evecs = V_sorted;
    if (rescale != 0) evals_asc *= std::ldexp(1.0, rescale);
    return evals_asc.allFinite() && evecs.allFinite();
}

bool arrowheadEigen(const Eigen::VectorXd& d, const Eigen::MatrixXd& B,
                    const Eigen::MatrixXd& A, Eigen::VectorXd& evals_asc,
                    Eigen::MatrixXd& evecs)
{
    const Eigen::Index p = d.size();
    const Eigen::Index k = A.rows();
    if (B.rows() != p || B.cols() != k || A.cols() != k || k < 1) return false;
    if (!d.allFinite() || !B.allFinite() || !A.allFinite()) return false;

    // Diagonalise the trailing block first. That is what makes each pass
    // below a genuine arrowhead: once A is diagonal the appended rows do
    // not couple to each other, so a border column meets a diagonal and
    // nothing else. A is k x k with k the number of rows an acquisition
    // added, so this eigendecomposition is free.
    const Eigen::MatrixXd As = 0.5 * (A + A.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> aes(As);
    if (aes.info() != Eigen::Success) return false;
    const Eigen::VectorXd a_ev = aes.eigenvalues();
    const Eigen::MatrixXd Bq = B * aes.eigenvectors();

    // Absorb one border column per pass. After a pass the leading part is
    // diagonal again in the accumulated basis, so the next column meets an
    // arrowhead too: k passes at O((p+k)^2) instead of one at O((p+k)^3).
    Eigen::VectorXd cur_d = d;
    Eigen::MatrixXd basis = Eigen::MatrixXd::Identity(p, p);

    for (Eigen::Index c = 0; c < k; ++c) {
        const Eigen::Index cur = cur_d.size();  // p + c

        // Border in the ORIGINAL coordinates: the coupling to the leading
        // block, then zero against every previously absorbed row, since
        // diagonalising A removed those couplings.
        Eigen::VectorXd raw = Eigen::VectorXd::Zero(cur);
        raw.head(p) = Bq.col(c);

        // Same border expressed in the basis the previous passes produced.
        const Eigen::VectorXd zc = basis.transpose() * raw;

        Eigen::VectorXd ev;
        Eigen::MatrixXd V;  // (cur + 1) x (cur + 1)
        if (!arrowheadEigenRankOne(cur_d, zc, a_ev(c), ev, V)) return false;

        // Extend the accumulated basis by the coordinate this pass added,
        // then rotate it into the new eigenvectors.
        Eigen::MatrixXd grown =
            Eigen::MatrixXd::Zero(basis.rows() + 1, cur + 1);
        grown.topLeftCorner(basis.rows(), cur) = basis;
        grown(basis.rows(), cur) = 1.0;
        basis = grown * V;
        cur_d = ev;
    }

    // Back out of the basis A was diagonalised in. Everything above works
    // in coordinates where the trailing block is diagonal, so the trailing
    // rows of the accumulated eigenvectors are expressed in Qa's columns
    // and have to be rotated back before a caller can use them against the
    // original matrix. For k = 1 this is a sign and hides itself.
    evecs = basis;
    evecs.bottomRows(k) = aes.eigenvectors() * basis.bottomRows(k);
    evals_asc = cur_d;
    return evals_asc.allFinite() && evecs.allFinite() &&
           evals_asc.size() == p + k && evecs.rows() == p + k;
}

}  // namespace gpr::linalg
