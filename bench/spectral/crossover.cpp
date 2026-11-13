// Crossover of dense Cholesky against the spectral, FFT and multipole
// approximations that the notes consider, and of libm exp against the
// Sollya minimax polynomial. Prints one JSON object per measurement.
// Nothing here is wired into a search.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <cstdio>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

extern "C" {
void dpotrf_(const char*, const int*, double*, const int*, int*);
void openblas_set_num_threads(int);
}

namespace {

using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

double best_of(int repeats, const std::function<void()>& fn) {
    double best = 1e300;
    for (int i = 0; i < repeats; ++i) {
        const auto t0 = Clock::now();
        fn();
        best = std::min(best, seconds(t0, Clock::now()));
    }
    return best;
}

void require(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "check failed: " << what << "\n";
        std::exit(1);
    }
}

// Column-major Cholesky factor of an SPD matrix. Returns false on failure.
bool cholesky(std::vector<double>& a, int n) {
    int info = 0;
    const char uplo[] = "L";
    dpotrf_(uplo, &n, a.data(), &n, &info);
    return info == 0;
}

// Squared-exponential used by the Sexpat spectral density: k = exp(-||r||^2 / l^2).
double se(const double* x, const double* y, int d, double inv_l2) {
    double q = 0.0;
    for (int a = 0; a < d; ++a) {
        const double r = x[a] - y[a];
        q += r * r;
    }
    return std::exp(-inv_l2 * q);
}

void fill_se(std::vector<double>& a, const std::vector<double>& x, int n, int d,
             double inv_l2) {
    a.assign(static_cast<std::size_t>(n) * n, 0.0);
    for (int j = 0; j < n; ++j) {
        for (int i = j; i < n; ++i) {
            const double k =
                se(x.data() + static_cast<std::size_t>(i) * d,
                   x.data() + static_cast<std::size_t>(j) * d, d, inv_l2);
            a[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * n] = k;
            a[static_cast<std::size_t>(j) + static_cast<std::size_t>(i) * n] = k;
        }
    }
    for (int i = 0; i < n; ++i)
        a[static_cast<std::size_t>(i) * (n + 1)] += 1e-12;
}

// Joint energy-gradient kernel. Point i occupies rows [i*(1+d), (i+1)*(1+d)).
void fill_joint(std::vector<double>& a, const std::vector<double>& x, int n,
                int d, double inv_l2) {
    const int m = n * (1 + d);
    a.assign(static_cast<std::size_t>(m) * m, 0.0);
    const double s = inv_l2;
    for (int j = 0; j < n; ++j) {
        const double* y = x.data() + static_cast<std::size_t>(j) * d;
        for (int i = j; i < n; ++i) {
            const double* xi = x.data() + static_cast<std::size_t>(i) * d;
            double q = 0.0;
            for (int a = 0; a < d; ++a) {
                const double r = xi[a] - y[a];
                q += r * r;
            }
            const double k = std::exp(-s * q);
            const int bi = i * (1 + d);
            const int bj = j * (1 + d);
            auto at = [&](int r, int c) -> double& {
                return a[static_cast<std::size_t>(r) +
                         static_cast<std::size_t>(c) * m];
            };
            at(bi, bj) = k;
            for (int b = 0; b < d; ++b) {
                const double rb = xi[b] - y[b];
                at(bi, bj + 1 + b) = k * (2.0 * s * rb);
                at(bi + 1 + b, bj) = k * (-2.0 * s * rb);
            }
            for (int a = 0; a < d; ++a) {
                const double ra = xi[a] - y[a];
                for (int b = 0; b < d; ++b) {
                    const double rb = xi[b] - y[b];
                    const double dab = a == b ? 1.0 : 0.0;
                    at(bi + 1 + a, bj + 1 + b) =
                        k * (2.0 * s * dab - 4.0 * s * s * ra * rb);
                }
            }
            if (i != j) {
                for (int r = 0; r < 1 + d; ++r)
                    for (int c = 0; c < 1 + d; ++c)
                        at(bj + c, bi + r) = at(bi + r, bj + c);
            }
        }
    }
    for (int i = 0; i < m; ++i) a[static_cast<std::size_t>(i) * (m + 1)] += 1e-10;
}

std::vector<double> random_points(int n, int d, std::mt19937& rng) {
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<double> x(static_cast<std::size_t>(n) * d);
    for (double& v : x) v = normal(rng);
    return x;
}

void report(const std::string& kind, const std::string& body) {
    std::cout << "{\"kind\":\"" << kind << "\"," << body << "}\n";
}

void time_cholesky_sizes() {
    std::mt19937 rng(1);
    for (int n : {64, 128, 256, 512, 1024, 2048, 4096}) {
        std::vector<double> a(static_cast<std::size_t>(n) * n);
        std::normal_distribution<double> normal(0.0, 1.0);
        for (int j = 0; j < n; ++j) {
            for (int i = j; i < n; ++i) {
                const double v = normal(rng);
                a[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * n] = v;
                a[static_cast<std::size_t>(j) + static_cast<std::size_t>(i) * n] = v;
            }
            a[static_cast<std::size_t>(j) * (n + 1)] += n;
        }
        auto work = a;
        require(cholesky(work, n), "spd cholesky");
        const int reps = n <= 1024 ? 5 : 3;
        const double sec = best_of(reps, [&] {
            work = a;
            require(cholesky(work, n), "spd cholesky repeat");
        });
        report("cholesky",
               "\"n\":" + std::to_string(n) + ",\"seconds\":" + std::to_string(sec) +
                   ",\"repeats\":" + std::to_string(reps));
    }
}

void time_exact_kernel() {
    std::mt19937 rng(2);
    const double inv_l2 = 1.0;
    struct Case {
        int n, d;
    };
    // performance.org quotes 40 observations and D=6 (matrix 280).
    // Oxirane is 7 atoms (D=21). A few hundred geometries at D=69 is the
    // upper end named in the task.
    for (Case c : {Case{40, 6}, Case{64, 6}, Case{128, 6}, Case{32, 21},
                   Case{64, 21}, Case{128, 21}, Case{32, 69}, Case{64, 69}}) {
        const auto x = random_points(c.n, c.d, rng);
        std::vector<double> energy, joint;
        const double fill_e = best_of(3, [&] { fill_se(energy, x, c.n, c.d, inv_l2); });
        auto factor = energy;
        require(cholesky(factor, c.n), "energy cholesky");
        const double factor_e =
            best_of(c.n >= 128 ? 3 : 5, [&] {
                factor = energy;
                require(cholesky(factor, c.n), "energy cholesky repeat");
            });
        const int m = c.n * (1 + c.d);
        double fill_j = 0, factor_j = 0;
        bool joint_ok = m <= 5000;
        if (joint_ok) {
            fill_j = best_of(1, [&] { fill_joint(joint, x, c.n, c.d, inv_l2); });
            factor = joint;
            joint_ok = cholesky(factor, m);
            if (joint_ok) {
                factor_j = best_of(m >= 2000 ? 1 : 3, [&] {
                    factor = joint;
                    require(cholesky(factor, m), "joint cholesky");
                });
            }
        }
        report("exact_kernel",
               "\"n\":" + std::to_string(c.n) + ",\"d\":" + std::to_string(c.d) +
                   ",\"joint_rows\":" + std::to_string(m) +
                   ",\"fill_energy_s\":" + std::to_string(fill_e) +
                   ",\"factor_energy_s\":" + std::to_string(factor_e) +
                   ",\"fill_joint_s\":" + std::to_string(fill_j) +
                   ",\"factor_joint_s\":" + std::to_string(factor_j) +
                   ",\"joint_factored\":" + (joint_ok ? "true" : "false"));
    }
}

struct Rff {
    int f = 0;
    int d = 0;
    double scale = 0;
    std::vector<double> omega;  // f * d
    std::vector<double> phase;
};

Rff make_rff(int f, int d, double inv_l2, std::mt19937& rng) {
    // omega ~ N(0, 2/l^2) so E[cos(omega·r)] = exp(-||r||^2 / l^2).
    Rff model;
    model.f = f;
    model.d = d;
    model.scale = std::sqrt(2.0 / f);
    model.omega.resize(static_cast<std::size_t>(f) * d);
    model.phase.resize(f);
    std::normal_distribution<double> normal(0.0, std::sqrt(2.0 * inv_l2));
    std::uniform_real_distribution<double> uni(0.0, 2.0 * M_PI);
    for (double& w : model.omega) w = normal(rng);
    for (double& b : model.phase) b = uni(rng);
    return model;
}

double rff_kernel(const Rff& model, const double* x, const double* y) {
    double acc = 0.0;
    for (int j = 0; j < model.f; ++j) {
        double dx = model.phase[j];
        double dy = model.phase[j];
        const double* w = model.omega.data() + static_cast<std::size_t>(j) * model.d;
        for (int a = 0; a < model.d; ++a) {
            dx += w[a] * x[a];
            dy += w[a] * y[a];
        }
        acc += std::cos(dx) * std::cos(dy);
    }
    return model.scale * model.scale * acc;
}

void time_rff() {
    std::mt19937 rng(3);
    const double inv_l2 = 1.0;
    for (int d : {6, 21, 69}) {
        for (int n : {40, 128, 256}) {
            // Geometries of a saddle search lie on a short path, not in a
        // high-dimensional Gaussian. A unit-Gaussian cloud in d=69 has
        // pairwise kernels that underflow, and the relative error is then
        // a division by zero.
        std::vector<double> x(static_cast<std::size_t>(n) * d);
        std::normal_distribution<double> noise(0.0, 0.02);
        for (int i = 0; i < n; ++i) {
            x[static_cast<std::size_t>(i) * d] = 0.15 * i;
            for (int a = 1; a < d; ++a)
                x[static_cast<std::size_t>(i) * d + a] = noise(rng);
        }
            std::vector<double> exact;
            fill_se(exact, x, n, d, inv_l2);
            auto factor = exact;
            require(cholesky(factor, n), "rff reference cholesky");
            const double exact_s = best_of(3, [&] {
                factor = exact;
                cholesky(factor, n);
            });
            std::uniform_int_distribution<int> pick(0, n - 1);
            for (int f : {64, 256, 1024, 4096}) {
                auto model_rng = rng;
                const auto t0 = Clock::now();
                const Rff model = make_rff(f, d, inv_l2, model_rng);
                // Normal equations of the cosine features: F x F.
                std::vector<double> z(static_cast<std::size_t>(n) * f);
                for (int i = 0; i < n; ++i) {
                    const double* xi = x.data() + static_cast<std::size_t>(i) * d;
                    for (int j = 0; j < f; ++j) {
                        double dot = model.phase[j];
                        const double* w =
                            model.omega.data() + static_cast<std::size_t>(j) * d;
                        for (int a = 0; a < d; ++a) dot += w[a] * xi[a];
                        z[static_cast<std::size_t>(i) * f + j] = model.scale * std::cos(dot);
                    }
                }
                std::vector<double> g(static_cast<std::size_t>(f) * f, 0.0);
                for (int j = 0; j < f; ++j) {
                    for (int i = j; i < f; ++i) {
                        double acc = 0.0;
                        for (int t = 0; t < n; ++t)
                            acc += z[static_cast<std::size_t>(t) * f + i] *
                                   z[static_cast<std::size_t>(t) * f + j];
                        g[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * f] = acc;
                        g[static_cast<std::size_t>(j) + static_cast<std::size_t>(i) * f] = acc;
                    }
                    g[static_cast<std::size_t>(j) * (f + 1)] += 1e-8;
                }
                require(cholesky(g, f), "rff normal equations");
                const double build_s = seconds(t0, Clock::now());
                double max_rel = 0.0;
                double max_abs = 0.0;
                int near = 0;
                for (int s = 0; s < 64; ++s) {
                    const int i = pick(model_rng);
                    const int j = pick(model_rng);
                    const double truth =
                        se(x.data() + static_cast<std::size_t>(i) * d,
                           x.data() + static_cast<std::size_t>(j) * d, d, inv_l2);
                    const double hat =
                        rff_kernel(model, x.data() + static_cast<std::size_t>(i) * d,
                                   x.data() + static_cast<std::size_t>(j) * d);
                    max_abs = std::max(max_abs, std::abs(hat - truth));
                    if (truth > 1e-3) {
                        max_rel = std::max(max_rel, std::abs(hat - truth) / truth);
                        ++near;
                    }
                }
                report("rff",
                       "\"n\":" + std::to_string(n) + ",\"d\":" + std::to_string(d) +
                           ",\"features\":" + std::to_string(f) +
                           ",\"build_s\":" + std::to_string(build_s) +
                           ",\"exact_factor_s\":" + std::to_string(exact_s) +
                           ",\"max_abs\":" + std::to_string(max_abs) +
                           ",\"max_rel_near\":" + std::to_string(max_rel) +
                           ",\"near_pairs\":" + std::to_string(near) +
                           ",\"beats_exact\":" +
                           (build_s < exact_s ? "true" : "false"));
            }
        }
    }
}

// Physicist's Gauss-Hermite via the Golub-Welsch tridiagonal eigenproblem.
void gauss_hermite(int q, std::vector<double>& nodes, std::vector<double>& weights) {
    std::vector<double> diag(q, 0.0), off(q - 1);
    for (int i = 0; i < q - 1; ++i) off[i] = std::sqrt(0.5 * (i + 1));
    // Jacobi rotations until off-diagonals vanish. q <= 64.
    for (int sweep = 0; sweep < 80; ++sweep) {
        double off_max = 0.0;
        for (double v : off) off_max = std::max(off_max, std::abs(v));
        if (off_max < 1e-14) break;
        for (int i = 0; i < q - 1; ++i) {
            if (std::abs(off[i]) < 1e-15) continue;
            const double tau = (diag[i + 1] - diag[i]) / (2.0 * off[i]);
            const double t = (tau >= 0 ? 1.0 : -1.0) /
                             (std::abs(tau) + std::sqrt(1.0 + tau * tau));
            const double c = 1.0 / std::sqrt(1.0 + t * t);
            const double s = t * c;
            const double d0 = diag[i];
            const double d1 = diag[i + 1];
            diag[i] = d0 - t * off[i];
            diag[i + 1] = d1 + t * off[i];
            off[i] = 0.0;
            if (i > 0) off[i - 1] = c * off[i - 1] - s * 0.0;
            (void)s;
            (void)c;
        }
    }
    // The Jacobi sweep above is incomplete for the eigenvectors. Use a
    // small dense QR-free method: characteristic polynomial is unnecessary.
    // Fall back to the known three-term recurrence evaluated by Newton on
    // the eigenvalues of the tridiagonal, with weights from the derivative
    // of the Hermite polynomial. Implemented below by a simple QL sweep
    // that also tracks the first eigenvector component.
    std::vector<double> e(off);
    std::vector<double> v0(q, 0.0);
    v0[0] = 1.0;
    // Recompute properly with a compact QL (Numerical Recipes tqli) so the
    // weights are the squared first components.
    diag.assign(q, 0.0);
    for (int i = 0; i < q - 1; ++i) e[i] = std::sqrt(0.5 * (i + 1));
    e.push_back(0.0);
    std::vector<double> z(static_cast<std::size_t>(q) * q, 0.0);
    for (int i = 0; i < q; ++i) z[static_cast<std::size_t>(i) * (q + 1)] = 1.0;
    for (int l = 0; l < q; ++l) {
        int iter = 0;
        for (;;) {
            int m = l;
            for (; m < q - 1; ++m) {
                const double dd = std::abs(diag[m]) + std::abs(diag[m + 1]);
                if (std::abs(e[m]) <= 1e-15 * dd) break;
            }
            if (m == l) break;
            require(++iter < 80, "hermite ql");
            double g = (diag[l + 1] - diag[l]) / (2.0 * e[l]);
            double r = std::sqrt(g * g + 1.0);
            g = diag[m] - diag[l] + e[l] / (g + std::copysign(r, g));
            double s = 1.0, c = 1.0, p = 0.0;
            for (int i = m - 1; i >= l; --i) {
                double f = s * e[i];
                const double b = c * e[i];
                r = std::sqrt(f * f + g * g);
                e[i + 1] = r;
                if (r < 1e-30) {
                    diag[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = diag[i + 1] - p;
                r = (diag[i] - g) * s + 2.0 * c * b;
                p = s * r;
                diag[i + 1] = g + p;
                g = c * r - b;
                for (int k = 0; k < q; ++k) {
                    const double zij =
                        z[static_cast<std::size_t>(k) + static_cast<std::size_t>(i + 1) * q];
                    const double zik =
                        z[static_cast<std::size_t>(k) + static_cast<std::size_t>(i) * q];
                    z[static_cast<std::size_t>(k) + static_cast<std::size_t>(i + 1) * q] =
                        s * zik + c * zij;
                    z[static_cast<std::size_t>(k) + static_cast<std::size_t>(i) * q] =
                        c * zik - s * zij;
                }
            }
            diag[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    nodes.resize(q);
    weights.resize(q);
    for (int i = 0; i < q; ++i) {
        nodes[i] = diag[i];
        const double v = z[static_cast<std::size_t>(i) * q];  // first row
        weights[i] = std::sqrt(M_PI) * v * v;
    }
}

void time_qff() {
    const double inv_l2 = 1.0;
    const double length = 1.0;
    for (int q : {4, 8, 16, 32}) {
        std::vector<double> nodes, weights;
        gauss_hermite(q, nodes, weights);
        double mass = 0.0;
        for (double w : weights) mass += w / std::sqrt(M_PI);
        require(std::abs(mass - 1.0) < 1e-8, "hermite weights sum to 1");
        std::vector<double> omega(q), alpha(q);
        for (int i = 0; i < q; ++i) {
            alpha[i] = weights[i] / std::sqrt(M_PI);
            omega[i] = 2.0 * nodes[i] / length;
        }
        auto kernel = [&](double x, double y) {
            double acc = 0.0;
            const double r = x - y;
            for (int i = 0; i < q; ++i) acc += alpha[i] * std::cos(omega[i] * r);
            return acc;
        };
        const double k0 = kernel(0.0, 0.0);
        const double k1 = kernel(0.0, 0.5);
        const double truth = std::exp(-inv_l2 * 0.25);
        require(std::abs(k0 - 1.0) < 1e-8, "qff diagonal");
        double max_rel = 0.0;
        for (int i = 0; i <= 40; ++i) {
            const double r = -2.0 + 0.1 * i;
            const double hat = kernel(0.0, r);
            const double exact = std::exp(-inv_l2 * r * r);
            max_rel = std::max(max_rel, std::abs(hat - exact) / std::max(exact, 1e-16));
        }
        // Product features in d dimensions: (2q)^d. Report the count, do not
        // allocate it once it exceeds the dense matrix it would replace.
        report("qff",
               "\"nodes\":" + std::to_string(q) +
                   ",\"features_1d\":" + std::to_string(2 * q) +
                   ",\"max_rel_1d\":" + std::to_string(max_rel) +
                   ",\"rel_at_half\":" + std::to_string(std::abs(k1 - truth) / truth) +
                   ",\"features_d6\":" + std::to_string(static_cast<long long>(std::pow(2 * q, 6))) +
                   ",\"features_d21\":\"overflow\"");
        (void)k1;
    }
}

void fft_radix2(std::vector<double>& re, std::vector<double>& im, bool inverse) {
    const int n = static_cast<int>(re.size());
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const double ang = (inverse ? 2.0 : -2.0) * M_PI / len;
        const double wre = std::cos(ang);
        const double wim = std::sin(ang);
        for (int i = 0; i < n; i += len) {
            double cre = 1.0, cim = 0.0;
            for (int j = 0; j < len / 2; ++j) {
                const int u = i + j;
                const int v = u + len / 2;
                const double vre = cre * re[v] - cim * im[v];
                const double vim = cre * im[v] + cim * re[v];
                re[v] = re[u] - vre;
                im[v] = im[u] - vim;
                re[u] += vre;
                im[u] += vim;
                const double nre = cre * wre - cim * wim;
                cim = cre * wim + cim * wre;
                cre = nre;
            }
        }
    }
    if (inverse) {
        for (int i = 0; i < n; ++i) {
            re[i] /= n;
            im[i] /= n;
        }
    }
}

void time_toeplitz() {
    for (int n : {128, 512, 2048, 8192}) {
        const int m = 2 * n;
        std::vector<double> col(n);
        for (int i = 0; i < n; ++i) col[i] = std::exp(-0.5 * i * i / 64.0);
        std::vector<double> circ_re(m), circ_im(m);
        circ_re[0] = col[0];
        for (int i = 1; i < n; ++i) {
            circ_re[i] = col[i];
            circ_re[m - i] = col[i];
        }
        fft_radix2(circ_re, circ_im, false);
        std::vector<double> x(n), y_dense(n), y_fft(n);
        std::mt19937 rng(4);
        std::normal_distribution<double> normal(0.0, 1.0);
        for (double& v : x) v = normal(rng);
        auto dense = [&] {
            for (int i = 0; i < n; ++i) {
                double acc = 0.0;
                for (int j = 0; j < n; ++j) acc += col[std::abs(i - j)] * x[j];
                y_dense[i] = acc;
            }
        };
        auto fast = [&] {
            std::vector<double> re(m), im(m);
            for (int i = 0; i < n; ++i) re[i] = x[i];
            fft_radix2(re, im, false);
            for (int i = 0; i < m; ++i) {
                const double a = re[i] * circ_re[i] - im[i] * circ_im[i];
                const double b = re[i] * circ_im[i] + im[i] * circ_re[i];
                re[i] = a;
                im[i] = b;
            }
            fft_radix2(re, im, true);
            for (int i = 0; i < n; ++i) y_fft[i] = re[i];
        };
        dense();
        fast();
        double max_abs = 0.0;
        for (int i = 0; i < n; ++i) max_abs = std::max(max_abs, std::abs(y_dense[i] - y_fft[i]));
        require(max_abs < 1e-8 * n, "toeplitz fft matches dense");
        const double dense_s = n <= 2048 ? best_of(3, dense) : best_of(1, dense);
        const double fft_s = best_of(5, fast);
        // One Cholesky of the same Toeplitz matrix, for the solve-vs-matvec
        // comparison. Skip the factor past 2048; the matvec comparison is
        // the SKI primitive.
        double chol_s = -1.0;
        if (n <= 2048) {
            std::vector<double> a(static_cast<std::size_t>(n) * n);
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i)
                    a[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * n] =
                        col[std::abs(i - j)];
            for (int i = 0; i < n; ++i) a[static_cast<std::size_t>(i) * (n + 1)] += 1e-12;
            auto work = a;
            require(cholesky(work, n), "toeplitz cholesky");
            chol_s = best_of(n <= 512 ? 3 : 1, [&] {
                work = a;
                cholesky(work, n);
            });
        }
        report("toeplitz",
               "\"n\":" + std::to_string(n) + ",\"dense_matvec_s\":" + std::to_string(dense_s) +
                   ",\"fft_matvec_s\":" + std::to_string(fft_s) +
                   ",\"cholesky_s\":" + std::to_string(chol_s) +
                   ",\"matvec_abs\":" + std::to_string(max_abs));
    }
}

struct Ball {
    std::vector<int> index;
    double center[3]{};
    double radius = 0;
    double mass = 0;
    int left = -1;
    int right = -1;
};

double barnes_hut(const std::vector<double>& pts, const std::vector<double>& q,
                  std::vector<double>& out, int d, double theta) {
    const int n = static_cast<int>(q.size());
    require(d == 3, "barnes hut is the 3D opening-angle tree");
    std::vector<Ball> nodes;
    nodes.reserve(2 * n);
    std::function<int(std::vector<int>)> build = [&](std::vector<int> idx) -> int {
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(Ball{});
        Ball& node = nodes[id];
        node.index = idx;
        double c[3] = {0, 0, 0};
        for (int i : idx)
            for (int a = 0; a < 3; ++a) c[a] += pts[static_cast<std::size_t>(i) * 3 + a];
        for (int a = 0; a < 3; ++a) node.center[a] = c[a] / idx.size();
        node.radius = 0;
        node.mass = 0;
        for (int i : idx) {
            node.mass += q[i];
            double r2 = 0;
            for (int a = 0; a < 3; ++a) {
                const double e = pts[static_cast<std::size_t>(i) * 3 + a] - node.center[a];
                r2 += e * e;
            }
            node.radius = std::max(node.radius, std::sqrt(r2));
        }
        if (idx.size() <= 8) return id;
        int axis = 0;
        double spread = -1;
        for (int a = 0; a < 3; ++a) {
            double lo = 1e300, hi = -1e300;
            for (int i : idx) {
                const double v = pts[static_cast<std::size_t>(i) * 3 + a];
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            if (hi - lo > spread) {
                spread = hi - lo;
                axis = a;
            }
        }
        const double mid = node.center[axis];
        std::vector<int> L, R;
        for (int i : idx) {
            if (pts[static_cast<std::size_t>(i) * 3 + axis] < mid) L.push_back(i);
            else R.push_back(i);
        }
        if (L.empty() || R.empty()) return id;
        nodes[id].index.clear();
        const int left = build(std::move(L));
        const int right = build(std::move(R));
        nodes[id].left = left;
        nodes[id].right = right;
        return id;
    };
    std::vector<int> all(n);
    std::iota(all.begin(), all.end(), 0);
    nodes.reserve(static_cast<std::size_t>(4 * n));
    const int root = build(std::move(all));
    out.assign(n, 0.0);
    std::function<void(int, int)> walk = [&](int target, int node_id) {
        const Ball& node = nodes[node_id];
        double dist2 = 0;
        for (int a = 0; a < 3; ++a) {
            const double e = pts[static_cast<std::size_t>(target) * 3 + a] - node.center[a];
            dist2 += e * e;
        }
        const double dist = std::sqrt(dist2);
        const bool leaf = node.left < 0;
        if (!leaf && dist > 0 && node.radius / dist < theta) {
            out[target] += node.mass * std::exp(-dist2);
            return;
        }
        if (leaf) {
            for (int j : node.index) {
                if (j == target) {
                    out[target] += q[j];
                    continue;
                }
                double r2 = 0;
                for (int a = 0; a < 3; ++a) {
                    const double e = pts[static_cast<std::size_t>(target) * 3 + a] -
                                     pts[static_cast<std::size_t>(j) * 3 + a];
                    r2 += e * e;
                }
                out[target] += q[j] * std::exp(-r2);
            }
            return;
        }
        walk(target, node.left);
        walk(target, node.right);
    };
    const auto t0 = Clock::now();
    for (int i = 0; i < n; ++i) walk(i, root);
    const double bh_s = seconds(t0, Clock::now());
    std::vector<double> direct(n, 0.0);
    const auto t1 = Clock::now();
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double r2 = 0;
            for (int a = 0; a < 3; ++a) {
                const double e = pts[static_cast<std::size_t>(i) * 3 + a] -
                                 pts[static_cast<std::size_t>(j) * 3 + a];
                r2 += e * e;
            }
            direct[i] += q[j] * std::exp(-r2);
        }
    }
    const double direct_s = seconds(t1, Clock::now());
    double num = 0, den = 0;
    for (int i = 0; i < n; ++i) {
        const double e = out[i] - direct[i];
        num += e * e;
        den += direct[i] * direct[i];
    }
    report("barnes_hut",
           "\"n\":" + std::to_string(n) + ",\"d\":3,\"theta\":" + std::to_string(theta) +
               ",\"tree_s\":" + std::to_string(bh_s) +
               ",\"direct_s\":" + std::to_string(direct_s) +
               ",\"rel_l2\":" + std::to_string(std::sqrt(num / std::max(den, 1e-300))));
    return bh_s;
}

// Degree-10 minimax polynomial on [-ln2/2, ln2/2], coefficients rounded to
// binary64 by Sollya roundcoefficients. supnorm upper bound 3.0478e-16.
constexpr double kPoly[] = {
    1.0,
    1.0000000000000064,
    0.49999999999997286,
    0.16666666666557742,
    4.166666666842604e-2,
    8.33333338466586e-3,
    1.3888888499132617e-3,
    1.9841171384145565e-4,
    2.4801917693499156e-5,
    2.763976828264542e-6,
    2.7488441595451e-7,
};
constexpr int kPolyDegree = 10;

double horner(double r) {
    double y = kPoly[kPolyDegree];
    for (int k = kPolyDegree - 1; k >= 0; --k) y = std::fma(y, r, kPoly[k]);
    return y;
}

double exp_minimax(double x) {
    if (std::isnan(x)) return x;
    if (x > 709.0) return std::numeric_limits<double>::infinity();
    if (x < -745.0) return 0.0;
    constexpr double log2e = 1.4426950408889634;
    constexpr double ln2_hi = 0.6931471803691238;     // 0x1.62e42fee00000p-1
    constexpr double ln2_lo = 1.9082149292705877e-10;  // ln2 - ln2_hi
    const double k = std::nearbyint(x * log2e);
    double r = std::fma(-k, ln2_hi, x);
    r = std::fma(-k, ln2_lo, r);
    return std::ldexp(horner(r), static_cast<int>(k));
}

void time_exp() {
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> close(-2.0, 0.0);
    std::uniform_real_distribution<double> mid(-8.0, -2.0);
    std::uniform_real_distribution<double> far(-40.0, -8.0);
    constexpr int n = 1 << 20;
    std::vector<double> x(n), y(n);
    for (int i = 0; i < n; ++i) {
        const double u = std::generate_canonical<double, 16>(rng);
        x[i] = u < 0.7 ? close(rng) : u < 0.9 ? mid(rng) : far(rng);
    }
    auto libm = [&] {
        for (int i = 0; i < n; ++i) y[i] = std::exp(x[i]);
    };
    auto mini = [&] {
        for (int i = 0; i < n; ++i) y[i] = exp_minimax(x[i]);
    };
    libm();
    std::vector<double> ref = y;
    mini();
    double max_rel = 0.0;
    long mismatches = 0;
    for (int i = 0; i < n; ++i) {
        if (y[i] != ref[i]) ++mismatches;
        if (ref[i] == 0.0) continue;
        max_rel = std::max(max_rel, std::abs(y[i] - ref[i]) / ref[i]);
    }
    const double libm_s = best_of(5, libm);
    const double mini_s = best_of(5, mini);
    // Kernel assembly: pairwise SE on n_pts geometries in d dimensions.
    constexpr int npts = 192;
    constexpr int d = 21;
    const auto pts = random_points(npts, d, rng);
    auto assemble = [&](auto exp_fn) {
        double acc = 0.0;
        for (int i = 0; i < npts; ++i) {
            for (int j = 0; j < npts; ++j) {
                double q = 0.0;
                const double* a = pts.data() + static_cast<std::size_t>(i) * d;
                const double* b = pts.data() + static_cast<std::size_t>(j) * d;
                for (int t = 0; t < d; ++t) {
                    const double r = a[t] - b[t];
                    q += r * r;
                }
                acc += exp_fn(-q);
            }
        }
        return acc;
    };
    double sink = 0;
    const double asm_libm = best_of(5, [&] { sink += assemble([](double z) { return std::exp(z); }); });
    const double asm_mini = best_of(5, [&] { sink += assemble([](double z) { return exp_minimax(z); }); });
    // Matérn 5/2 and 3/2 radial factors share the same exp. Time the
    // derivative block (energy, gradient, Hessian channels) on top of it.
    auto matern52 = [&](auto exp_fn) {
        double acc = 0.0;
        for (int i = 0; i < npts; ++i) {
            for (int j = i; j < npts; ++j) {
                double q = 0.0;
                const double* a = pts.data() + static_cast<std::size_t>(i) * d;
                const double* b = pts.data() + static_cast<std::size_t>(j) * d;
                for (int t = 0; t < d; ++t) {
                    const double r = a[t] - b[t];
                    q += r * r;
                }
                const double radius = std::sqrt(q);
                const double scaled = std::sqrt(5.0) * radius;
                const double decay = exp_fn(-scaled);
                const double energy = (1.0 + scaled + scaled * scaled / 3.0) * decay;
                const double phi = (1.0 + scaled) * decay;
                acc += energy + phi;
            }
        }
        return acc;
    };
    const double m52_libm =
        best_of(5, [&] { sink += matern52([](double z) { return std::exp(z); }); });
    const double m52_mini =
        best_of(5, [&] { sink += matern52([](double z) { return exp_minimax(z); }); });
    auto matern32 = [&](auto exp_fn) {
        double acc = 0.0;
        for (int i = 0; i < npts; ++i) {
            for (int j = i; j < npts; ++j) {
                double q = 0.0;
                const double* a = pts.data() + static_cast<std::size_t>(i) * d;
                const double* b = pts.data() + static_cast<std::size_t>(j) * d;
                for (int t = 0; t < d; ++t) {
                    const double r = a[t] - b[t];
                    q += r * r;
                }
                const double scaled = std::sqrt(3.0) * std::sqrt(q);
                acc += (1.0 + scaled) * exp_fn(-scaled);
            }
        }
        return acc;
    };
    const double m32_libm =
        best_of(5, [&] { sink += matern32([](double z) { return std::exp(z); }); });
    const double m32_mini =
        best_of(5, [&] { sink += matern32([](double z) { return exp_minimax(z); }); });
    if (sink == 0.0) std::cerr << "sink\n";
    report("exp",
           "\"calls\":" + std::to_string(n) +
               ",\"libm_s\":" + std::to_string(libm_s) +
               ",\"minimax_s\":" + std::to_string(mini_s) +
               ",\"max_rel_vs_libm\":" + [&] {
                   char buf[64];
                   std::snprintf(buf, sizeof buf, "%.3e", max_rel);
                   return std::string(buf);
               }() +
               ",\"mismatches\":" + std::to_string(mismatches) +
               ",\"assembly_points\":" + std::to_string(npts) + ",\"assembly_d\":" +
               std::to_string(d) + ",\"se_libm_s\":" + std::to_string(asm_libm) +
               ",\"se_minimax_s\":" + std::to_string(asm_mini) +
               ",\"matern52_libm_s\":" + std::to_string(m52_libm) +
               ",\"matern52_minimax_s\":" + std::to_string(m52_mini) +
               ",\"matern32_libm_s\":" + std::to_string(m32_libm) +
               ",\"matern32_minimax_s\":" + std::to_string(m32_mini) +
               ",\"degree\":10,\"certified_reduced_rel_hi\":3.0477921036457334e-16");
}

int chebyshev_degree(const std::vector<double>& coeff, double tol) {
    const int n = static_cast<int>(coeff.size()) - 1;
    for (int deg = 0; deg <= n; ++deg) {
        double tail = 0.0;
        for (int k = deg + 1; k <= n; ++k) tail += std::abs(coeff[k]);
        if (tail <= tol) return deg;
    }
    return n;
}

void chebyshev_path() {
    constexpr int n = 256;
    auto analyse = [&](const char* name, auto path) {
        // One Cartesian coordinate. Lobatto nodes, DCT-I coefficients.
        std::vector<double> f(n + 1), c(n + 1);
        for (int j = 0; j <= n; ++j) {
            const double t = std::cos(M_PI * j / n);
            const double s = 0.5 * (t + 1.0);  // path parameter in [0, 1]
            f[j] = path(s);
        }
        for (int k = 0; k <= n; ++k) {
            double acc = 0.0;
            for (int j = 0; j <= n; ++j) {
                const double w = (j == 0 || j == n) ? 0.5 : 1.0;
                acc += w * f[j] * std::cos(M_PI * k * j / n);
            }
            const double wk = (k == 0 || k == n) ? 1.0 / n : 2.0 / n;
            c[k] = wk * acc;
        }
        // Alias bound: the tail of the discrete coefficients bounds the
        // uniform truncation error of this sampled path.
        auto max_err = [&](int deg) {
            double err = 0.0;
            for (int j = 0; j <= n; ++j) {
                const double t = std::cos(M_PI * j / n);
                double acc = c[0];
                for (int k = 1; k <= deg; ++k)
                    acc += c[k] * std::cos(k * std::acos(t));
                err = std::max(err, std::abs(acc - f[j]));
            }
            return err;
        };
        int deg_01 = n;
        for (int deg = 0; deg <= n; ++deg) {
            if (max_err(deg) <= 0.01) {
                deg_01 = deg;
                break;
            }
        }
        report("chebyshev_path",
               std::string("\"name\":\"") + name +
                   "\",\"tail_degree_0.01A\":" + std::to_string(chebyshev_degree(c, 0.01)) +
                   ",\"reconstruct_degree_0.01A\":" + std::to_string(deg_01) +
                   ",\"err_degree_8\":" + std::to_string(max_err(8)) +
                   ",\"err_degree_18\":" + std::to_string(max_err(18)) +
                   ",\"err_full\":" + std::to_string(max_err(n)) +
                   ",\"c8\":" + std::to_string(c[8]) + ",\"c32\":" + std::to_string(c[32]));
    };
    analyse("smooth_stretch", [](double s) {
        return 2.0 * s + 0.3 * std::sin(M_PI * s);
    });
    analyse("sharp_saddle", [](double s) {
        const double stretch = 2.0 * s;
        const double kink = 0.8 * std::exp(-0.5 * std::pow((s - 0.5) / 0.03, 2.0));
        return stretch + kink;
    });
}

}  // namespace

int main() {
    openblas_set_num_threads(1);
    std::cout.setf(std::ios::scientific);
    std::cout.precision(16);
    time_cholesky_sizes();
    time_exact_kernel();
    time_rff();
    time_qff();
    time_toeplitz();
    {
        std::mt19937 rng(6);
        std::normal_distribution<double> normal(0.0, 1.0);
        for (int n : {256, 1024, 4096}) {
            std::vector<double> pts(static_cast<std::size_t>(n) * 3), q(n, 1.0);
            for (double& v : pts) v = normal(rng);
            for (double theta : {0.5, 0.15}) barnes_hut(pts, q, q, 3, theta);
        }
    }
    time_exp();
    chebyshev_path();
    return 0;
}
