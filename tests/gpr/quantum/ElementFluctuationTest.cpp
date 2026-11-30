// SPDX-License-Identifier: MIT
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

#include "gpr/quantum/ElementFluctuation.h"

using namespace gpr::quantum::elementfluct;
namespace {
int checks = 0;
void check(bool value, const std::string& what)
{
    ++checks;
    if (!value) throw std::runtime_error("Element fluctuation: " + what);
}

// The corrected ratio for a curvature given as a function of tau.
double ratioOn(const Mesh& mesh, Eigen::Index d,
               const std::function<Matrix(double)>& h, const Matrix& reference)
{
    const Nodes nodes = meshNodes(mesh);
    return logRatio(
        mesh, d, [&](Eigen::Index g) { return h(nodes.tau(g)); }, reference);
}

// log |det(M - I)| of the 2d-dimensional monodromy of u'' = V(tau) u over one
// period, RK4.
double logMonodromy(Eigen::Index d, double period,
                    const std::function<Matrix(double)>& V, int steps)
{
    const Eigen::Index n = 2 * d;
    Matrix Y = Matrix::Identity(n, n);
    const double h = period / steps;
    const auto rhs = [&](double t, const Matrix& y) {
        Matrix f(n, n);
        f.topRows(d) = y.bottomRows(d);
        f.bottomRows(d) = V(t) * y.topRows(d);
        return f;
    };
    for (int s = 0; s < steps; ++s) {
        const double t = s * h;
        const Matrix k1 = rhs(t, Y), k2 = rhs(t + h / 2, Y + h / 2 * k1),
                     k3 = rhs(t + h / 2, Y + h / 2 * k2),
                     k4 = rhs(t + h, Y + h * k3);
        Y += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4);
    }
    return std::log(std::abs((Y - Matrix::Identity(n, n)).determinant()));
}

double sech2(double x)
{
    const double c = std::cosh(x);
    return 1 / (c * c);
}
}  // namespace

int main()
{
    std::cout << std::unitbuf << std::setprecision(12);
    // Gauss-Lobatto rule: exact for degree 2p - 1, exact derivative of degree
    // p.
    for (int p: {2, 5, 12}) {
        const Lobatto r = lobatto(p);
        check(std::abs(r.weights.sum() - 2) < 1e-13,
              "weights sum to the interval length");
        const double integral =
            (r.weights.array() * r.nodes.array().pow(2 * p - 2)).sum();
        check(std::abs(integral - 2. / (2 * p - 1)) < 1e-13,
              "rule integrates degree 2p - 2 exactly");
        const Vector f = r.nodes.array().pow(p),
                     df = p * r.nodes.array().pow(p - 1);
        check((r.derivative * f - df).cwiseAbs().maxCoeff() < 1e-10 * p * p,
              "derivative matrix is exact for degree p");
    }

    // Constant curvature: the periodic ratio is [sinh(beta w / 2) / sinh(beta W
    // / 2)]^2 per mode. After the first-order tail the error is second order in
    // dH = w^2 - W^2 over the unresolved modes, about dH^2 beta^4 / (16 pi^4)
    // (2/3) (2/N)^3 on N nodes, so each case checks a mesh where that is small
    // and that halving the node spacing cuts the error by at least four.
    struct Case {
        double beta, w, W, tolerance;
        Eigen::Index elements;
        int order;
    };
    for (const Case c: {Case{12, 1.3, .7, 1e-6, 64, 10},
                        Case{300, .87, .38, 2e-3, 192, 12}}) {
        const double exact = 2 * (std::log(std::sinh(c.beta * c.w / 2)) -
                                  std::log(std::sinh(c.beta * c.W / 2)));
        const Matrix W = Matrix::Constant(1, 1, c.W * c.W);
        const auto H = [&](double) {
            return Matrix::Constant(1, 1, c.w * c.w);
        };
        const double got =
            ratioOn(uniformMesh(c.beta, c.elements, c.order), 1, H, W);
        const double coarse =
            ratioOn(uniformMesh(c.beta, c.elements / 2, c.order), 1, H, W);
        std::cout << "beta w " << c.beta * c.w << ": element " << got
                  << " (coarse " << coarse << ") exact " << exact << "\n";
        check(std::abs(got - exact) < c.tolerance,
              "constant curvature matches the sinh ratio");
        check(std::abs(coarse - exact) > 4 * std::abs(got - exact),
              "the error falls with the node spacing");
        // Three uncoupled modes add.
        const Vector w2 = (Vector(3) << c.w * c.w, 1.7, .2).finished(),
                     W2 = (Vector(3) << c.W * c.W, 1.1, .3).finished();
        double exact3 = 0;
        for (int a = 0; a < 3; ++a)
            exact3 += 2 * (std::log(std::sinh(c.beta * std::sqrt(w2(a)) / 2)) -
                           std::log(std::sinh(c.beta * std::sqrt(W2(a)) / 2)));
        const double got3 = ratioOn(
            uniformMesh(c.beta, c.elements, c.order), 3,
            [&](double) { return Matrix(w2.asDiagonal()); },
            Matrix(W2.asDiagonal()));
        check(std::abs(got3 - exact3) < 3 * c.tolerance, "uncoupled modes add");
        // A mesh graded on an arbitrary point, as fine everywhere, gives the
        // same ratio.
        const double graded = ratioOn(
            kinkMesh(c.beta, {c.beta / 3}, c.beta / 20,
                     c.beta / (2 * c.elements), c.beta / c.elements, c.order),
            1, H, W);
        check(std::abs(graded - exact) < c.tolerance,
              "a graded mesh gives the same ratio");
    }

    // A kink-shaped curvature against the periodic Gel'fand-Yaglom monodromy.
    // Here dH is confined to the kink, so the second-order remainder is small.
    {
        const double beta = 20, W = .6, a = 3, width = .4;
        const auto bump = [&](double t) {
            return sech2((t - beta / 2) / width);
        };
        const auto V1 = [&](double t) {
            return Matrix::Constant(1, 1, W * W + a * bump(t));
        };
        const Matrix R1 = Matrix::Constant(1, 1, W * W);
        const double reference =
            logMonodromy(1, beta, V1, 200000) -
            logMonodromy(
                1, beta, [&](double) { return R1; }, 200000);
        const Mesh mesh = kinkMesh(beta, {beta / 2}, 4 * width, .1, 1., 10);
        const double got = ratioOn(mesh, 1, V1, R1);
        std::cout << "1D kink: element " << got << " monodromy " << reference
                  << " on " << mesh.nodes() << " nodes\n";
        check(std::abs(got - reference) < 1e-6 * std::abs(reference),
              "1D kink matches the monodromy");

        // det(M - I) of the 4 x 4 monodromy cancels between entries near
        // e^(beta w), so the coupled reference uses a shorter period, where
        // double precision holds it, and must agree with itself on doubling the
        // steps.
        const double beta2 = 8, width2 = .25;
        const auto V2 = [&](double t) {
            const double s = sech2((t - beta2 / 2) / width2);
            return Matrix(
                (Matrix(2, 2) << .36 + 3 * s, .8 * s, .8 * s, 1.21 + 1.5 * s)
                    .finished());
        };
        const Matrix R2 = (Matrix(2, 2) << .36, 0, 0, 1.21).finished();
        const auto reference2At = [&](int steps) {
            return logMonodromy(2, beta2, V2, steps) -
                   logMonodromy(
                       2, beta2, [&](double) { return R2; }, steps);
        };
        const double reference2 = reference2At(200000),
                     doubled = reference2At(400000);
        check(std::abs(reference2 - doubled) < 1e-9,
              "the coupled monodromy reference is converged");
        const double got2 = ratioOn(
            kinkMesh(beta2, {beta2 / 2}, 4 * width2, .05, .5, 10), 2, V2, R2);
        std::cout << "2D coupled kink: element " << got2 << " monodromy "
                  << reference2 << " (doubled steps " << doubled << ")\n";
        check(std::abs(got2 - reference2) < 1e-7 * std::abs(reference2),
              "coupled kink matches the monodromy");
    }

    // Zero mode removed by bordering equals lim det(J + eps M) / eps.
    {
        const double beta = 9, k = 2 * std::numbers::pi / beta;
        const auto u = [&](double t) { return 2 + std::cos(k * t); };
        const auto V = [&](double t) {
            return -k * k * std::cos(k * t) / u(t);
        };
        const Mesh mesh = uniformMesh(beta, 12, 10);
        const Nodes nodes = meshNodes(mesh);
        const Pencil p = assemble(mesh, 1, [&](Eigen::Index g) {
            return Matrix::Constant(1, 1, V(nodes.tau(g)));
        });
        Vector zero(nodes.tau.size());
        for (Eigen::Index g = 0; g < zero.size(); ++g)
            zero(g) = u(nodes.tau(g));
        const PrimedLogDet primed = primedLogDeterminant(p, zero);
        check(std::abs(primed.norm - 4.5 * beta) < 1e-10 * beta,
              "B is the mass-weighted norm of the zero mode");
        const double eps = 1e-7;
        const LogDet shifted =
            logDeterminant(Sparse(p.operatorMatrix + eps * p.mass));
        std::cout << "bordered " << primed.logAbs << " limit "
                  << shifted.logAbs - std::log(eps) << "\n";
        check(shifted.negative == 0, "the positive zero mode is the lowest");
        check(std::abs(primed.logAbs - (shifted.logAbs - std::log(eps))) < 1e-5,
              "bordering equals the shifted limit");
    }

    // Fredholm ratio det(I + G_R M dH) with the exact periodic Green's
    // function.
    const auto allNodes = [](const Mesh& mesh) {
        std::vector<Eigen::Index> all(meshNodes(mesh).tau.size());
        for (std::size_t g = 0; g < all.size(); ++g)
            all[g] = static_cast<Eigen::Index>(g);
        return all;
    };
    const auto fredholmOn = [&](const Mesh& mesh, Eigen::Index d,
                                const std::function<Matrix(double)>& h,
                                const Matrix& reference,
                                const std::vector<Eigen::Index>& support) {
        const Nodes nodes = meshNodes(mesh);
        return fredholmLogRatio(
            mesh, d, support, [&](Eigen::Index g) { return h(nodes.tau(g)); },
            reference);
    };
    {
        // The kernel is the exact resolvent of the reference.
        const double wk = .7, betak = 6;
        for (double t: {.3, 2.1, 5.2}) {
            const double cosh = std::cosh(wk * (betak / 2 - t)) /
                                (2 * wk * std::sinh(betak * wk / 2));
            check(std::abs(periodicKernel(wk, betak, t) - cosh) < 1e-14 * cosh,
                  "kernel is the periodic resolvent");
        }
        check(std::abs(periodicKernel(wk, betak, .4) -
                       periodicKernel(wk, betak, -.4)) < 1e-15 &&
                  std::abs(periodicKernel(wk, betak, .4) -
                           periodicKernel(wk, betak, betak + .4)) < 1e-15,
              "kernel is even and periodic");
        check(std::isfinite(periodicKernel(.87, 300, 150)) &&
                  periodicKernel(.87, 300, 150) > 0,
              "kernel stays finite when beta w is large");

        // With the discrete reference inverse the Fredholm ratio is the pencil
        // ratio exactly; the first-order tail then restores the continuum.
        const auto pencilRaw = [&](const Mesh& mesh, Eigen::Index d,
                                   const std::function<Matrix(double)>& h,
                                   const Matrix& reference) {
            const Nodes nodes = meshNodes(mesh);
            const auto curvature = [&](Eigen::Index g) {
                return h(nodes.tau(g));
            };
            return logDeterminant(assemble(mesh, d, curvature).operatorMatrix)
                       .logAbs -
                   logDeterminant(
                       assemble(mesh, d,
                                [&](Eigen::Index) { return reference; })
                           .operatorMatrix)
                       .logAbs;
        };
        const auto tailOn = [&](const Mesh& mesh,
                                const std::function<Matrix(double)>& h,
                                const Matrix& reference) {
            const Nodes nodes = meshNodes(mesh);
            return tailCorrection(mesh, reference, [&](Eigen::Index g) {
                return h(nodes.tau(g));
            });
        };
        for (const Case c: {Case{12, 1.3, .7, 1e-6, 64, 10},
                            Case{300, .87, .38, 2e-3, 192, 12}}) {
            const double exact = 2 * (std::log(std::sinh(c.beta * c.w / 2)) -
                                      std::log(std::sinh(c.beta * c.W / 2)));
            const Matrix W = Matrix::Constant(1, 1, c.W * c.W);
            const auto H = [&](double) {
                return Matrix::Constant(1, 1, c.w * c.w);
            };
            const Mesh mesh = uniformMesh(c.beta, c.elements, c.order);
            const FredholmRatio got = fredholmOn(mesh, 1, H, W, allNodes(mesh));
            const double raw = pencilRaw(mesh, 1, H, W),
                         corrected = got.logAbs + tailOn(mesh, H, W);
            std::cout << "Fredholm beta w " << c.beta * c.w << ": "
                      << got.logAbs << " pencil " << raw << " corrected "
                      << corrected << " exact " << exact << "\n";
            check(got.sign == 1,
                  "a positive pencil has a positive Fredholm determinant");
            check(std::abs(got.logAbs - raw) < 1e-9 * std::abs(raw),
                  "the Fredholm ratio is the pencil ratio");
            check(std::abs(corrected - exact) < c.tolerance,
                  "the corrected Fredholm ratio matches the sinh ratio");
        }

        const double beta = 20, Wf = .6, a = 3, width = .4;
        const auto bump = [&](double t) {
            return sech2((t - beta / 2) / width);
        };
        const auto V1 = [&](double t) {
            return Matrix::Constant(1, 1, Wf * Wf + a * bump(t));
        };
        const Matrix R1 = Matrix::Constant(1, 1, Wf * Wf);
        const double reference =
            logMonodromy(1, beta, V1, 200000) -
            logMonodromy(
                1, beta, [&](double) { return R1; }, 200000);
        const Mesh mesh = kinkMesh(beta, {beta / 2}, 4 * width, .1, 1., 10);
        const Nodes nodes = meshNodes(mesh);
        std::vector<Eigen::Index> window;
        for (Eigen::Index g = 0; g < nodes.tau.size(); ++g)
            if (a * bump(nodes.tau(g)) > 1e-15) window.push_back(g);
        const double full = fredholmOn(mesh, 1, V1, R1, allNodes(mesh)).logAbs;
        const double kink = fredholmOn(mesh, 1, V1, R1, window).logAbs;
        const double corrected = kink + tailOn(mesh, V1, R1);
        std::cout << "Fredholm 1D kink: " << corrected << " on "
                  << window.size() << " of " << nodes.tau.size()
                  << " nodes, monodromy " << reference << "\n";
        check(
            std::abs(full - pencilRaw(mesh, 1, V1, R1)) < 1e-9 * std::abs(full),
            "Fredholm 1D kink is the pencil ratio");
        check(std::abs(corrected - reference) < 1e-7 * std::abs(reference),
              "Fredholm 1D kink matches the monodromy");
        check(std::abs(kink - full) < 1e-12 * std::abs(full),
              "the support of dH alone gives the same ratio");
        check(window.size() < static_cast<std::size_t>(nodes.tau.size()),
              "the support is smaller than the mesh");

        const double beta2 = 8, width2 = .25;
        const auto V2 = [&](double t) {
            const double s = sech2((t - beta2 / 2) / width2);
            return Matrix(
                (Matrix(2, 2) << .36 + 3 * s, .8 * s, .8 * s, 1.21 + 1.5 * s)
                    .finished());
        };
        const Matrix R2 = (Matrix(2, 2) << .36, 0, 0, 1.21).finished();
        const double reference2 =
            logMonodromy(2, beta2, V2, 200000) -
            logMonodromy(
                2, beta2, [&](double) { return R2; }, 200000);
        const Mesh mesh2 =
            kinkMesh(beta2, {beta2 / 2}, 4 * width2, .05, .5, 10);
        const double coupled =
            fredholmOn(mesh2, 2, V2, R2, allNodes(mesh2)).logAbs +
            tailOn(mesh2, V2, R2);
        std::cout << "Fredholm 2D coupled kink: " << coupled << " monodromy "
                  << reference2 << "\n";
        check(std::abs(coupled - reference2) < 1e-7 * std::abs(reference2),
              "Fredholm coupled kink matches the monodromy");
    }
    {
        // The bordered Fredholm ratio removes an exact zero mode as the pencil
        // does.
        const double beta = 9, k = 2 * std::numbers::pi / beta;
        const auto u = [&](double t) { return 2 + std::cos(k * t); };
        const auto V = [&](double t) {
            return Matrix::Constant(1, 1, -k * k * std::cos(k * t) / u(t));
        };
        const Matrix R = Matrix::Constant(1, 1, .5);
        const Mesh mesh = uniformMesh(beta, 24, 10);
        const Nodes nodes = meshNodes(mesh);
        const auto h = [&](Eigen::Index g) { return V(nodes.tau(g)); };
        Vector zero(nodes.tau.size());
        for (Eigen::Index g = 0; g < zero.size(); ++g)
            zero(g) = u(nodes.tau(g));
        const double pencil =
            primedLogDeterminant(assemble(mesh, 1, h), zero).logAbs -
            logDeterminant(assemble(mesh, 1, [&](Eigen::Index) { return R; })
                               .operatorMatrix)
                .logAbs;
        const FredholmRatio fredholm =
            fredholmLogRatio(mesh, 1, allNodes(mesh), h, R, zero);
        std::cout << "primed: Fredholm " << fredholm.logAbs << " pencil "
                  << pencil << "\n";
        check(std::abs(fredholm.norm - 4.5 * beta) < 1e-10 * beta,
              "the Fredholm border uses B = u^T M u");
        check(std::abs(fredholm.logAbs - pencil) < 1e-9 * std::abs(pencil),
              "the bordered Fredholm ratio is the pencil's");
    }
    std::cout << checks << " element fluctuation checks passed\n";
}
