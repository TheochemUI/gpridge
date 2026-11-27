// SPDX-License-Identifier: MIT
#include <Eigen/QR>
#include <cmath>
#include <iostream>
#include <numbers>
#include <string>

#include "gpr/quantum/RingBathKernel.h"

using namespace gpr::quantum;
using ringbath::Matrix;
using ringbath::Vector;
namespace {
int checks = 0;
void check(bool value, const std::string& what)
{
    ++checks;
    if (!value) throw std::runtime_error("Ring bath kernel: " + what);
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
double minEigenvalue(const Matrix& A)
{
    Eigen::SelfAdjointEigenSolver<Matrix> s(.5 * (A + A.transpose()),
                                            Eigen::EigenvaluesOnly);
    return s.eigenvalues().minCoeff();
}
Matrix springs(Eigen::Index N, Eigen::Index d, double betaN)
{
    Matrix S = Matrix::Zero(N * d, N * d);
    const double k = 1 / (betaN * betaN);
    for (Eigen::Index j = 0; j < N; ++j) {
        S.block(j * d, j * d, d, d) += 2 * k * Matrix::Identity(d, d);
        S.block(j * d, ((j + 1) % N) * d, d, d) -= k * Matrix::Identity(d, d);
        S.block(j * d, ((j + N - 1) % N) * d, d, d) -=
            k * Matrix::Identity(d, d);
    }
    return S;
}

// Environment of n coordinates coupled to d ring coordinates; A >= .3 I.
struct Environment {
    Matrix A, C;
};
Environment environment(Eigen::Index n, Eigen::Index d, double couplingScale)
{
    Matrix L = Matrix::Zero(n, n);
    Environment e;
    e.C.resize(n, d);
    for (Eigen::Index j = 0; j < n; ++j) {
        L(j, j) = .4 + .04 * j;
        if (j) L(j, j - 1) = .17;
        for (Eigen::Index k = 0; k < d; ++k)
            e.C(j, k) = couplingScale * (std::sin(.19 * (j + 1) * (k + 1)) +
                                         .1 * std::cos(.31 * (j + k + 1)));
    }
    e.A = L * L.transpose() + .3 * Matrix::Identity(n, n);
    return e;
}
Matrix krylovBasis(const Environment& e, int blocks)
{
    Matrix candidates(e.C.rows(), blocks * e.C.cols());
    Matrix block = e.C;
    for (int b = 0; b < blocks; ++b) {
        candidates.middleCols(b * e.C.cols(), e.C.cols()) = block;
        block = (e.A * block).eval();
    }
    Eigen::HouseholderQR<Matrix> qr(candidates);
    return qr.householderQ() * Matrix::Identity(e.C.rows(), candidates.cols());
}

// The coupled cubic well of the rate posterior test, plus a ring kernel K.
Vector gradientV(const Vector& x)
{
    return (Vector(2) << x(0) - x(0) * x(0) + .6 * x(0) * x(1),
            4 * x(1) + .3 * x(0) * x(0))
        .finished();
}
Matrix hessianV(const Vector& x)
{
    return (Matrix(2, 2) << 1 - 2 * x(0) + .6 * x(1), .6 * x(0), .6 * x(0), 4)
        .finished();
}
double energyV(const Vector& x)
{
    return .5 * x(0) * x(0) - x(0) * x(0) * x(0) / 3 + 2 * x(1) * x(1) +
           .3 * x(0) * x(0) * x(1);
}
Vector stack(const std::vector<Vector>& q)
{
    Vector x(2 * q.size());
    for (std::size_t j = 0; j < q.size(); ++j)
        x.segment(2 * j, 2) = q[j];
    return x;
}
double ringEnergy(const std::vector<Vector>& q, double betaN, const Matrix& K)
{
    const auto N = q.size();
    double U = 0;
    for (std::size_t j = 0; j < N; ++j)
        U += .5 * (q[(j + 1) % N] - q[j]).squaredNorm() / (betaN * betaN) +
             energyV(q[j]);
    const Vector x = stack(q);
    return U + .5 * x.dot(K * x);
}
Vector ringGradient(const std::vector<Vector>& q, double betaN, const Matrix& K)
{
    const auto N = static_cast<Eigen::Index>(q.size());
    Vector g = springs(N, 2, betaN) * stack(q) + K * stack(q);
    for (Eigen::Index j = 0; j < N; ++j)
        g.segment(2 * j, 2) += gradientV(q[j]);
    return g;
}
Matrix ringHessian(const std::vector<Vector>& q, double betaN, const Matrix& K)
{
    const auto N = static_cast<Eigen::Index>(q.size());
    Matrix H = springs(N, 2, betaN) + K;
    for (Eigen::Index j = 0; j < N; ++j)
        H.block(2 * j, 2 * j, 2, 2) += hessianV(q[j]);
    return H;
}
std::vector<Vector> solve(std::vector<Vector> q, double betaN, const Matrix& K)
{
    const auto N = static_cast<Eigen::Index>(q.size());
    for (int iteration = 0; iteration < 200; ++iteration) {
        const Vector g = ringGradient(q, betaN, K);
        if (g.norm() < 1e-12) return q;
        Eigen::SelfAdjointEigenSolver<Matrix> s(ringHessian(q, betaN, K));
        Vector tangent(2 * N);
        for (Eigen::Index j = 0; j < N; ++j)
            tangent.segment(2 * j, 2) = q[(j + 1) % N] - q[(j + N - 1) % N];
        Eigen::Index phase = -1;
        if (tangent.norm() > 1e-8) {
            tangent.normalize();
            double best = .9;
            for (Eigen::Index k = 0; k < 2 * N; ++k) {
                const double overlap =
                    std::abs(s.eigenvectors().col(k).dot(tangent));
                if (overlap > best) best = overlap, phase = k;
            }
        }
        Vector step = Vector::Zero(2 * N);
        for (Eigen::Index k = 0; k < 2 * N; ++k)
            if (k != phase)
                step += s.eigenvectors().col(k) *
                        (s.eigenvectors().col(k).dot(g) / s.eigenvalues()(k));
        step *= std::min(1., .2 / step.norm());
        for (Eigen::Index j = 0; j < N; ++j)
            q[j] -= step.segment(2 * j, 2);
    }
    throw std::runtime_error("ring Newton did not converge");
}
double logDetPrime(const Matrix& H, const std::vector<Vector>& q)
{
    const auto N = static_cast<Eigen::Index>(q.size());
    Eigen::SelfAdjointEigenSolver<Matrix> s(H);
    Vector tangent(2 * N);
    for (Eigen::Index j = 0; j < N; ++j)
        tangent.segment(2 * j, 2) = q[(j + 1) % N] - q[(j + N - 1) % N];
    tangent.normalize();
    Eigen::Index phase = 0;
    double best = 0;
    for (Eigen::Index k = 0; k < 2 * N; ++k)
        if (std::abs(s.eigenvectors().col(k).dot(tangent)) > best) {
            best = std::abs(s.eigenvectors().col(k).dot(tangent));
            phase = k;
        }
    double value = 0;
    for (Eigen::Index k = 0; k < 2 * N; ++k)
        if (k != phase) value += std::log(std::abs(s.eigenvalues()(k)));
    return value;
}
// ln k of the ring converged with kernel K, against the collapsed reactant at
// 0.
double logRate(const std::vector<Vector>& seedRing, double betaN,
               const Matrix& K)
{
    const auto q = solve(seedRing, betaN, K);
    const auto N = q.size();
    const std::vector<Vector> r(N, Vector::Zero(2));
    double length = 0;
    for (std::size_t j = 0; j < N; ++j)
        length += (q[(j + 1) % N] - q[j]).norm();
    const double reactantLogDet = 2 * ringHessian(r, betaN, K)
                                          .llt()
                                          .matrixLLT()
                                          .diagonal()
                                          .array()
                                          .log()
                                          .sum();
    return std::log(length) - .5 * logDetPrime(ringHessian(q, betaN, K), q) +
           .5 * reactantLogDet -
           betaN * (ringEnergy(q, betaN, K) - ringEnergy(r, betaN, K));
}
}  // namespace

int main()
{
    std::cout << std::unitbuf;
    // Exact elimination: the Schur complement of the joint system and
    // environment ring equals springs + V'' + K at every bead count.
    for (Eigen::Index N: {5, 6}) {
        constexpr Eigen::Index d = 2, n = 7;
        const double betaN = .7;
        const Environment e = environment(n, d, 1.);
        const Matrix Hqq = (Matrix(d, d) << 1.3, .2, .2, .9).finished();
        Matrix joint = springs(N, d + n, betaN);
        for (Eigen::Index j = 0; j < N; ++j) {
            const Eigen::Index o = j * (d + n);
            joint.block(o, o, d, d) += Hqq;
            joint.block(o + d, o, n, d) += e.C;
            joint.block(o, o + d, d, n) += e.C.transpose();
            joint.block(o + d, o + d, n, n) += e.A;
        }
        std::vector<Eigen::Index> system, bath;
        for (Eigen::Index j = 0; j < N; ++j)
            for (Eigen::Index c = 0; c < d + n; ++c)
                (c < d ? system : bath).push_back(j * (d + n) + c);
        const Matrix Jss = joint(system, system), Jsb = joint(system, bath),
                     Jbb = joint(bath, bath);
        const Matrix schur = Jss - Jsb * Jbb.llt().solve(Jsb.transpose());
        const Vector shifts = ringbath::matsubaraShifts(N, betaN);
        const Matrix identity = Matrix::Identity(n, n);
        for (auto potential:
             {ringbath::Potential::Frozen, ringbath::Potential::Relaxed}) {
            const auto kernel = ringbath::boundKernel(potential, e.C, identity,
                                                      e.A, .3, shifts);
            for (std::size_t k = 0; k < kernel.lower.size(); ++k)
                check((kernel.upper[k] - kernel.lower[k]).norm() < 1e-12,
                      "a full basis gives the exact kernel");
            Matrix local = Hqq;
            if (potential == ringbath::Potential::Relaxed)
                local -= e.C.transpose() * e.A.llt().solve(e.C);
            Matrix reduced =
                springs(N, d, betaN) + ringbath::ringMatrix(kernel.lower, N);
            for (Eigen::Index j = 0; j < N; ++j)
                reduced.block(j * d, j * d, d, d) += local;
            check((reduced - schur).norm() < 1e-11 * schur.norm(),
                  "eliminated environment ring matches the kernel at N=" +
                      std::to_string(N));
            if (potential == ringbath::Potential::Relaxed) {
                check(kernel.lower.front().norm() == 0,
                      "relaxed kernel vanishes on the centroid");
                for (std::size_t k = 1; k < kernel.lower.size(); ++k)
                    check(minEigenvalue(kernel.lower[k]) > 0,
                          "relaxed kernel is positive");
            }
        }
        // ringMatrix and projectRing are adjoint.
        std::vector<Matrix> blocks;
        for (Eigen::Index k = 0; k <= N / 2; ++k)
            blocks.push_back(
                (Matrix(d, d) << 1. + k, .3 * k, .3 * k, 2. - .1 * k)
                    .finished());
        Matrix W = Matrix::Random(N * d, N * d);
        W = (W + W.transpose()).eval();
        const auto projected = ringbath::projectRing(W, N, d);
        double sum = 0;
        for (Eigen::Index k = 0; k <= N / 2; ++k)
            sum += projected[k].cwiseProduct(blocks[k]).sum();
        check(std::abs((W * ringbath::ringMatrix(blocks, N)).trace() - sum) <
                  1e-10 * std::abs(sum),
              "projectRing is the adjoint of ringMatrix");
    }

    // A two-block Krylov basis of a 12-coordinate environment bounds every
    // Gamma_k in the Loewner order.
    const Environment e = environment(12, 2, .2);
    const Matrix Q = krylovBasis(e, 2);
    const double betaN = 12. / 24;
    const Eigen::Index N = 24;
    const Vector shifts = ringbath::matsubaraShifts(N, betaN);
    const Matrix full = Matrix::Identity(12, 12);
    for (auto potential:
         {ringbath::Potential::Frozen, ringbath::Potential::Relaxed}) {
        const auto bounded =
            ringbath::boundKernel(potential, e.C, Q, e.A * Q, .3, shifts);
        const auto exact =
            ringbath::boundKernel(potential, e.C, full, e.A, .3, shifts);
        bool ordered = true;
        for (std::size_t k = 0; k < bounded.lower.size(); ++k)
            ordered =
                ordered &&
                minEigenvalue(exact.lower[k] - bounded.lower[k]) > -1e-12 &&
                minEigenvalue(bounded.upper[k] - exact.lower[k]) > -1e-12;
        check(ordered,
              "Krylov bounds contain the exact kernel at every Matsubara "
              "frequency");
        check(
            minEigenvalue(ringbath::ringMatrix(bounded.upper, N) -
                          ringbath::ringMatrix(exact.lower, N)) > -1e-12 &&
                minEigenvalue(ringbath::ringMatrix(exact.lower, N) -
                              ringbath::ringMatrix(bounded.lower, N)) > -1e-12,
            "ring matrices inherit the Loewner order");
    }
    rejects(
        [&] {
            ringbath::boundKernel(ringbath::Potential::Relaxed, e.C, Q, e.A * Q,
                                  0., shifts);
        },
        "zero spectral bound cannot certify the static response");

    // First-order log rate under kernel errors, on the coupled cubic well.
    const auto bounded = ringbath::boundKernel(ringbath::Potential::Relaxed,
                                               e.C, Q, e.A * Q, .3, shifts);
    const auto exactKernel = ringbath::boundKernel(ringbath::Potential::Relaxed,
                                                   e.C, full, e.A, .3, shifts);
    const Matrix Kmid = ringbath::ringMatrix(bounded.midpoint(), N);
    std::vector<Vector> seedRing;
    for (Eigen::Index j = 0; j < N; ++j)
        seedRing.push_back(
            (Vector(2) << .55 + .45 * std::cos(2 * std::numbers::pi * j / N),
             -.05 - .03 * std::cos(2 * std::numbers::pi * j / N))
                .finished());
    const auto q = solve(seedRing, betaN, Kmid);
    const std::vector<Vector> r(N, Vector::Zero(2));
    ratepost::Ring ring;
    ring.beads = q;
    ring.hessian = ringHessian(q, betaN, Kmid);
    ring.reactant = Vector::Zero(2);
    ring.reactantHessian = ringHessian(r, betaN, Kmid);
    ring.reactantCurvature = hessianV(Vector::Zero(2));
    ring.betaN = betaN;
    const auto traceGradient = [](const Vector&, const Matrix& A) {
        return Vector(
            (Vector(2) << -2 * A(0, 0) + .6 * (A(0, 1) + A(1, 0)), .6 * A(0, 0))
                .finished());
    };
    const auto w = ratepost::logRateWeights(ring, traceGradient);
    const auto sensitivity = ringbath::logRateSensitivity(ring, w, bounded);
    const double base = logRate(q, betaN, Kmid);
    const auto derivative = [&](const std::vector<Matrix>& direction) {
        const Matrix dK = ringbath::ringMatrix(direction, N);
        const double h = 1e-5;
        return (logRate(q, betaN, Kmid + h * dK) -
                logRate(q, betaN, Kmid - h * dK)) /
               (2 * h);
    };
    {
        std::vector<Matrix> direction(N / 2 + 1, Matrix::Zero(2, 2));
        direction[1] << .7, -.2, -.2, .4;
        direction[3] << -.3, .5, .5, .1;
        double predicted = 0;
        for (std::size_t k = 0; k < direction.size(); ++k)
            predicted +=
                sensitivity.modeWeights[k].cwiseProduct(direction[k]).sum();
        const double fd = derivative(direction);
        std::cout << "kernel direction: finite difference " << fd << " weights "
                  << predicted << "\n";
        check(std::abs(fd - predicted) < 1e-5 * std::abs(fd),
              "kernel sensitivity matches finite differences");
    }
    {
        // The extremal error D^1/2 sign(M) D^1/2 / 2 attains the half-width.
        std::vector<Matrix> extremal;
        for (std::size_t k = 0; k < bounded.lower.size(); ++k) {
            const Matrix root =
                ringbath::positiveRoot(bounded.upper[k] - bounded.lower[k]);
            Eigen::SelfAdjointEigenSolver<Matrix> s(
                root * sensitivity.modeWeights[k] * root);
            const Matrix sign = s.eigenvectors() *
                                s.eigenvalues().cwiseSign().asDiagonal() *
                                s.eigenvectors().transpose();
            extremal.push_back(.5 * root * sign * root);
        }
        // Difference along the unit-scaled direction so solver noise stays
        // below the derivative; the functional is linear in the direction.
        double scale = 0;
        for (const auto& block: extremal)
            scale = std::max(scale, block.norm());
        std::vector<Matrix> unit;
        for (const auto& block: extremal)
            unit.push_back(block / scale);
        const double fd = derivative(unit) * scale;
        std::cout << "extremal kernel error: finite difference " << fd
                  << " half-width " << sensitivity.halfWidth
                  << " largest block " << scale << "\n";
        check(
            std::abs(fd - sensitivity.halfWidth) < 1e-5 * sensitivity.halfWidth,
            "the extremal kernel error attains the half-width");
        std::vector<Matrix> exactError;
        const auto mid = bounded.midpoint();
        for (std::size_t k = 0; k < mid.size(); ++k)
            exactError.push_back(exactKernel.lower[k] - mid[k]);
        double linear = 0;
        for (std::size_t k = 0; k < mid.size(); ++k)
            linear +=
                sensitivity.modeWeights[k].cwiseProduct(exactError[k]).sum();
        check(std::abs(linear) <= sensitivity.halfWidth,
              "the exact kernel error lies inside the half-width");
        const double exactShift =
            logRate(q, betaN, ringbath::ringMatrix(exactKernel.lower, N)) -
            base;
        std::cout << "exact kernel: ln k shift " << exactShift
                  << " first order " << linear << " half-width "
                  << sensitivity.halfWidth << "\n";
        check(std::abs(exactShift - linear) < .05 * std::abs(exactShift),
              "first order predicts the exact-kernel log rate");
    }
    const Vector x = stack(q);
    const double exactAction =
        .5 * x.dot(ringbath::ringMatrix(exactKernel.lower, N) * x);
    check(sensitivity.actionLower <= exactAction &&
              exactAction <= sensitivity.actionUpper,
          "certified environment action contains the exact value");
    std::cout << "environment action " << exactAction << " in ["
              << sensitivity.actionLower << ", " << sensitivity.actionUpper
              << "]\n";
    std::cout << checks << " ring bath kernel checks passed\n";
}
