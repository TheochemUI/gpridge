// SPDX-License-Identifier: MIT
#include <Eigen/LU>
#include <cmath>
#include <functional>
#include <iostream>
#include <numbers>
#include <string>

#include "gpr/quantum/InstantonRatePosterior.h"

using namespace gpr::quantum::ratepost;
namespace {
int checks = 0;
void check(bool value, const std::string& what)
{
    ++checks;
    if (!value) throw std::runtime_error("Instanton rate posterior: " + what);
}
template <class F>
void rejects(F call, const std::string& what)
{
    bool failed = false;
    try {
        call();
    } catch (const std::exception&) {
        failed = true;
    }
    check(failed, what);
}

// A smooth potential with its first three derivatives and a perturbation.
struct Model {
    Eigen::Index d;
    std::function<double(const Vector&, double)> energy;
    std::function<Vector(const Vector&, double)> gradient;
    std::function<Matrix(const Vector&, double)> hessian;
    CurvatureTraceGradient traceGradient;  // of the unperturbed V
    std::function<double(const Vector&)> v;
    std::function<Vector(const Vector&)> dv;
    std::function<Matrix(const Vector&)> d2v;
};

struct RingState {
    std::vector<Vector> beads;
};

double spring(double betaN)
{
    return 1 / (betaN * betaN);
}

Vector ringGradient(const Model& m, const std::vector<Vector>& q, double betaN,
                    double e)
{
    const auto N = static_cast<Eigen::Index>(q.size());
    Vector g(N * m.d);
    for (Eigen::Index j = 0; j < N; ++j)
        g.segment(j * m.d, m.d) =
            spring(betaN) * (2 * q[j] - q[(j + 1) % N] - q[(j + N - 1) % N]) +
            m.gradient(q[j], e);
    return g;
}

Matrix ringHessian(const Model& m, const std::vector<Vector>& q, double betaN,
                   double e)
{
    const auto N = static_cast<Eigen::Index>(q.size());
    const Eigen::Index d = m.d;
    Matrix H = Matrix::Zero(N * d, N * d);
    const Matrix I = Matrix::Identity(d, d);
    for (Eigen::Index j = 0; j < N; ++j) {
        H.block(j * d, j * d, d, d) =
            2 * spring(betaN) * I + m.hessian(q[j], e);
        H.block(j * d, ((j + 1) % N) * d, d, d) -= spring(betaN) * I;
        H.block(j * d, ((j + N - 1) % N) * d, d, d) -= spring(betaN) * I;
    }
    return H;
}

double ringEnergy(const Model& m, const std::vector<Vector>& q, double betaN,
                  double e)
{
    const auto N = q.size();
    double U = 0;
    for (std::size_t j = 0; j < N; ++j)
        U += .5 * spring(betaN) * (q[(j + 1) % N] - q[j]).squaredNorm() +
             m.energy(q[j], e);
    return U;
}

std::vector<Vector> solve(const Model& m, std::vector<Vector> q, double betaN,
                          double e)
{
    for (int iteration = 0; iteration < 200; ++iteration) {
        const Vector g = ringGradient(m, q, betaN, e);
        if (g.norm() < 1e-12) return q;
        // Newton step with the phase gauge fixed: drop the mode along the orbit
        // tangent.
        Eigen::SelfAdjointEigenSolver<Matrix> s(ringHessian(m, q, betaN, e));
        const auto N = static_cast<Eigen::Index>(q.size());
        Vector tangent(N * m.d);
        for (Eigen::Index j = 0; j < N; ++j)
            tangent.segment(j * m.d, m.d) = q[(j + 1) % N] - q[(j + N - 1) % N];
        Eigen::Index phase = -1;
        if (tangent.norm() > 1e-8) {
            tangent.normalize();
            double best = .9;
            for (Eigen::Index k = 0; k < N * m.d; ++k) {
                const double overlap =
                    std::abs(s.eigenvectors().col(k).dot(tangent));
                if (overlap > best) best = overlap, phase = k;
            }
        }
        Vector step = Vector::Zero(N * m.d);
        for (Eigen::Index k = 0; k < N * m.d; ++k)
            if (k != phase)
                step += s.eigenvectors().col(k) *
                        (s.eigenvectors().col(k).dot(g) / s.eigenvalues()(k));
        step *= std::min(1., .2 / step.norm());
        for (std::size_t j = 0; j < q.size(); ++j)
            q[j] -= step.segment(j * m.d, m.d);
    }
    throw std::runtime_error(
        "ring Newton did not converge: d=" + std::to_string(m.d) +
        " N=" + std::to_string(q.size()) + " e=" + std::to_string(e) +
        " residual=" + std::to_string(ringGradient(m, q, betaN, e).norm()));
}

double logDetPrime(const Matrix& H, const std::vector<Vector>& q)
{
    const auto N = static_cast<Eigen::Index>(q.size());
    const Eigen::Index d = q.front().size();
    Eigen::SelfAdjointEigenSolver<Matrix> s(H);
    Vector tangent(N * d);
    for (Eigen::Index j = 0; j < N; ++j)
        tangent.segment(j * d, d) = q[(j + 1) % N] - q[(j + N - 1) % N];
    tangent.normalize();
    Eigen::Index phase = 1;
    double best = 0;
    for (Eigen::Index k = 1; k < N * d; ++k)
        if (std::abs(s.eigenvectors().col(k).dot(tangent)) > best) {
            best = std::abs(s.eigenvectors().col(k).dot(tangent));
            phase = k;
        }
    double value = 0;
    for (Eigen::Index k = 0; k < N * d; ++k)
        if (k != phase) value += std::log(std::abs(s.eigenvalues()(k)));
    return value;
}

double logRate(const Model& m, const std::vector<Vector>& q,
               const std::vector<Vector>& r, double betaN, double e)
{
    const auto N = q.size();
    double length = 0;
    for (std::size_t j = 0; j < N; ++j)
        length += (q[(j + 1) % N] - q[j]).norm();
    const double reactantLogDet = ringHessian(m, r, betaN, e)
                                      .llt()
                                      .matrixLLT()
                                      .diagonal()
                                      .array()
                                      .log()
                                      .sum() *
                                  2;
    return std::log(length) - .5 * logDetPrime(ringHessian(m, q, betaN, e), q) +
           .5 * reactantLogDet -
           betaN * (ringEnergy(m, q, betaN, e) - ringEnergy(m, r, betaN, e));
}

Ring ringData(const Model& m, const std::vector<Vector>& q,
              const std::vector<Vector>& r, double betaN)
{
    Ring ring;
    ring.beads = q;
    ring.hessian = ringHessian(m, q, betaN, 0);
    ring.reactant = r.front();
    ring.reactantHessian = ringHessian(m, r, betaN, 0);
    ring.reactantCurvature = m.hessian(r.front(), 0);
    ring.betaN = betaN;
    return ring;
}

std::vector<Vector> seed(Eigen::Index N, const Vector& centre,
                         const Vector& amplitude)
{
    std::vector<Vector> q;
    for (Eigen::Index j = 0; j < N; ++j)
        q.push_back(centre +
                    amplitude * std::cos(2 * std::numbers::pi * j / N));
    return q;
}

// d ln k from the weights, including the explicit curvature channel.
double predicted(const Weights& w, const Model& m, const std::vector<Vector>& q,
                 const Vector& r)
{
    const auto N = static_cast<Eigen::Index>(q.size());
    Vector energies(N + 1);
    std::vector<Vector> gradients;
    std::vector<Matrix> curvatures;
    for (Eigen::Index j = 0; j < N; ++j) {
        energies(j) = m.v(q[j]);
        gradients.push_back(m.dv(q[j]));
        curvatures.push_back(m.d2v(q[j]));
    }
    energies(N) = m.v(r);
    gradients.push_back(m.dv(r));
    curvatures.push_back(m.d2v(r));
    return firstOrder(w, packChannels(energies, gradients), curvatures);
}

Model cubic()
{
    Model m;
    m.d = 1;
    m.v = [](const Vector& x) {
        return std::sin(1.3 * x(0)) + .4 * x(0) * x(0);
    };
    m.dv = [](const Vector& x) {
        return Vector::Constant(1, 1.3 * std::cos(1.3 * x(0)) + .8 * x(0));
    };
    m.d2v = [](const Vector& x) {
        return Matrix::Constant(1, 1, -1.69 * std::sin(1.3 * x(0)) + .8);
    };
    m.energy = [m](const Vector& x, double e) {
        return .5 * x(0) * x(0) - x(0) * x(0) * x(0) / 3 + e * m.v(x);
    };
    m.gradient = [m](const Vector& x, double e) {
        return Vector(Vector::Constant(1, x(0) - x(0) * x(0)) + e * m.dv(x));
    };
    m.hessian = [m](const Vector& x, double e) {
        return Matrix(Matrix::Constant(1, 1, 1 - 2 * x(0)) + e * m.d2v(x));
    };
    m.traceGradient = [](const Vector&, const Matrix& A) {
        return Vector::Constant(1, -2 * A(0, 0));
    };
    return m;
}

Model coupled()
{
    Model m;
    m.d = 2;
    m.v = [](const Vector& x) {
        return std::cos(.7 * x(0) + .4 * x(1)) + .3 * x(0) * x(1);
    };
    m.dv = [](const Vector& x) {
        const double s = -std::sin(.7 * x(0) + .4 * x(1));
        return Vector(
            (Vector(2) << .7 * s + .3 * x(1), .4 * s + .3 * x(0)).finished());
    };
    m.d2v = [](const Vector& x) {
        const double c = -std::cos(.7 * x(0) + .4 * x(1));
        return Matrix(
            (Matrix(2, 2) << .49 * c, .28 * c + .3, .28 * c + .3, .16 * c)
                .finished());
    };
    const auto V = [](const Vector& x) {
        return .5 * x(0) * x(0) - x(0) * x(0) * x(0) / 3 + 2 * x(1) * x(1) +
               .3 * x(0) * x(0) * x(1);
    };
    m.energy = [m, V](const Vector& x, double e) { return V(x) + e * m.v(x); };
    m.gradient = [m](const Vector& x, double e) {
        Vector g(2);
        g << x(0) - x(0) * x(0) + .6 * x(0) * x(1), 4 * x(1) + .3 * x(0) * x(0);
        return Vector(g + e * m.dv(x));
    };
    m.hessian = [m](const Vector& x, double e) {
        Matrix H(2, 2);
        H << 1 - 2 * x(0) + .6 * x(1), .6 * x(0), .6 * x(0), 4;
        return Matrix(H + e * m.d2v(x));
    };
    // d/dx and d/dy of tr(A grad^2 V) for the cubic coupling above.
    m.traceGradient = [](const Vector&, const Matrix& A) {
        return Vector(
            (Vector(2) << -2 * A(0, 0) + .6 * (A(0, 1) + A(1, 0)), .6 * A(0, 0))
                .finished());
    };
    return m;
}

void finiteDifference(const Model& m, Eigen::Index N, double beta,
                      const Vector& centre, const Vector& amplitude,
                      double tolerance, double* reference)
{
    const double betaN = beta / N;
    const auto q = solve(m, seed(N, centre, amplitude), betaN, 0);
    const auto r =
        solve(m, std::vector<Vector>(N, Vector::Zero(m.d)), betaN, 0);
    const Weights w = logRateWeights(ringData(m, q, r, betaN), m.traceGradient);
    check(w.phaseTangentOverlap > .99, "phase mode follows the orbit tangent");
    check(w.negativeEigenvalue < 0, "index-one ring");

    // The phase mode is exactly orthogonal to any bead-gradient field.
    Vector g(N * m.d);
    for (Eigen::Index j = 0; j < N; ++j)
        g.segment(j * m.d, m.d) = m.dv(q[j]);
    check(std::abs(w.phaseVector.dot(g)) < 1e-9 * g.norm(),
          "perturbation gradient is orthogonal to the phase mode");

    const double h = 1e-5;
    const auto qp = solve(m, q, betaN, h), qm = solve(m, q, betaN, -h);
    const auto rp = solve(m, r, betaN, h), rm = solve(m, r, betaN, -h);
    const double fd =
        (logRate(m, qp, rp, betaN, h) - logRate(m, qm, rm, betaN, -h)) /
        (2 * h);
    const double first = predicted(w, m, q, r.front());
    std::cout << "N=" << N << " d=" << m.d << " finite difference " << fd
              << " weights " << first << "\n";
    check(std::abs(fd - first) < tolerance * std::abs(fd),
          "first-order log rate matches finite differences");
    if (reference)
        check(std::abs(first - *reference) < 1e-8 * std::abs(*reference),
              "first-order log rate matches the 50-digit reference");

    // Second order of the exponent: U* changes by -g^T H^+ g e^2 / 2.
    const double U0 = ringEnergy(m, q, betaN, 0);
    const double h2 = 1e-3;
    const double second =
        (ringEnergy(m, solve(m, q, betaN, h2), betaN, h2) - 2 * U0 +
         ringEnergy(m, solve(m, q, betaN, -h2), betaN, -h2)) /
        (h2 * h2);
    check(std::abs(
              -betaN * second -
              2 * secondOrderExponent(w, betaN,
                                      [&] {
                                          std::vector<Vector> gj;
                                          for (Eigen::Index j = 0; j < N; ++j)
                                              gj.push_back(m.dv(q[j]));
                                          return gj;
                                      }())) < 1e-4 * std::abs(betaN * second),
          "second-order exponent matches the Newton decrement");

    // For v = sum_i a_i phi_i with independent unit a_i, Var = sum_i (d ln
    // k[phi_i])^2.
    const Eigen::Index sites = N + 1;
    const Eigen::Index channels = sites * (m.d + 1);
    Matrix J(channels, 3);
    for (int i = 0; i < 3; ++i) {
        const auto phi = [i](const Vector& x) {
            return std::sin((i + 1) * .9 * x(0) + .2 * i * x(x.size() - 1));
        };
        Vector energies(sites);
        std::vector<Vector> gradients;
        for (Eigen::Index s2 = 0; s2 < sites; ++s2) {
            const Vector& x = s2 < N ? q[s2] : r.front();
            energies(s2) = phi(x);
            Vector grad(m.d);
            for (Eigen::Index k = 0; k < m.d; ++k) {
                Vector xp = x, xm = x;
                xp(k) += 1e-6;
                xm(k) -= 1e-6;
                grad(k) = (phi(xp) - phi(xm)) / 2e-6;
            }
            gradients.push_back(grad);
        }
        J.col(i) = packChannels(energies, gradients);
    }
    const double var = variance(w, J * J.transpose());
    const double direct = (J.transpose() * w.channels).squaredNorm();
    check(std::abs(var - direct) < 1e-10 * direct, "basis variance identity");
}
}  // namespace

int main()
{
    const Model one = cubic();
    double reference = -3.5912629801151597;
    finiteDifference(one, 16, 12., Vector::Constant(1, .55),
                     Vector::Constant(1, .45), 1e-5, &reference);
    finiteDifference(one, 32, 12., Vector::Constant(1, .55),
                     Vector::Constant(1, .45), 1e-5, nullptr);
    const Model two = coupled();
    finiteDifference(two, 24, 12., (Vector(2) << .55, -.05).finished(),
                     (Vector(2) << .45, -.03).finished(), 1e-5, nullptr);

    {
        // A flat second coordinate makes the global ring translation along it
        // an exact zero mode; excluding it must reproduce the 1D weights.
        const double bN = 12. / 16;
        const auto q1 = solve(
            one, seed(16, Vector::Constant(1, .55), Vector::Constant(1, .45)),
            bN, 0);
        std::vector<Vector> q2;
        for (const auto& x: q1)
            q2.push_back((Vector(2) << x(0), .3).finished());
        Matrix H2 = Matrix::Zero(32, 32);
        const Matrix H1 = ringHessian(one, q1, bN, 0);
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 16; ++j) {
                H2(2 * i, 2 * j) = H1(i, j);
                if (i == j) H2(2 * i + 1, 2 * j + 1) = 2 * spring(bN);
                if ((i + 1) % 16 == j || (j + 1) % 16 == i)
                    H2(2 * i + 1, 2 * j + 1) = -spring(bN);
            }
        Ring flat;
        flat.beads = q2;
        flat.hessian = H2;
        flat.betaN = bN;
        Matrix excluded = Matrix::Zero(32, 1);
        for (int j = 0; j < 16; ++j)
            excluded(2 * j + 1, 0) = .25;
        rejects(
            [&] {
                logRateWeights(flat, [](const Vector&, const Matrix& A) {
                    return Vector((Vector(2) << -2 * A(0, 0), 0.).finished());
                });
            },
            "an unexcluded zero mode is rejected");
        flat.excludedModes = excluded;
        const Weights w2 =
            logRateWeights(flat, [](const Vector&, const Matrix& A) {
                return Vector((Vector(2) << -2 * A(0, 0), 0.).finished());
            });
        Ring line =
            ringData(one, q1, std::vector<Vector>(16, Vector::Zero(1)), bN);
        line.reactantHessian.resize(0, 0);
        const Weights w1 = logRateWeights(line, one.traceGradient);
        Vector e(16);
        std::vector<Vector> g1, g2;
        std::vector<Matrix> c1, c2;
        for (int j = 0; j < 16; ++j) {
            e(j) = one.v(q1[j]);
            g1.push_back(one.dv(q1[j]));
            g2.push_back((Vector(2) << one.dv(q1[j])(0), 0.).finished());
            c1.push_back(one.d2v(q1[j]));
            c2.push_back(
                (Matrix(2, 2) << one.d2v(q1[j])(0, 0), 0, 0, 0).finished());
        }
        const double a1 = firstOrder(w1, packChannels(e, g1), c1);
        const double a2 = firstOrder(w2, packChannels(e, g2), c2);
        check(std::abs(a1 - a2) < 1e-10 * std::abs(a1),
              "excluded zero mode reproduces the 1D weights");
    }
    const double betaN = 12. / 16;
    const auto q =
        solve(one, seed(16, Vector::Constant(1, .55), Vector::Constant(1, .45)),
              betaN, 0);
    const auto r =
        solve(one, std::vector<Vector>(16, Vector::Zero(1)), betaN, 0);
    Ring ring = ringData(one, q, r, betaN);
    Ring stable = ring;
    stable.hessian = ringHessian(one, r, betaN, 0);
    rejects([&] { logRateWeights(stable, one.traceGradient); },
            "a positive ring is not an instanton");
    Ring hot = ring;
    hot.betaN = -1;
    rejects([&] { logRateWeights(hot, one.traceGradient); },
            "nonpositive beta_N");
    rejects([&] { logRateWeights(ring, {}); }, "missing curvature derivative");
    const Weights w = logRateWeights(ring, one.traceGradient);
    rejects([&] { variance(w, Matrix::Identity(3, 3)); },
            "covariance of the wrong size");
    {
        // A phase eigenvalue that rounds slightly negative leaves the weights
        // unchanged.
        Ring shifted = ring;
        shifted.hessian -= (w.phaseEigenvalue + 1e-12) * w.phaseVector *
                           w.phaseVector.transpose();
        const Weights ws = logRateWeights(shifted, one.traceGradient);
        check(ws.phaseEigenvalue < 0, "shifted phase eigenvalue is negative");
        check((ws.channels - w.channels).cwiseAbs().maxCoeff() <
                  1e-8 * w.channels.cwiseAbs().maxCoeff(),
              "a slightly negative phase eigenvalue leaves the weights "
              "unchanged");
    }
    std::cout << checks << " instanton rate posterior checks passed\n";
}
