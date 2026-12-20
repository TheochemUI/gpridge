// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Dense>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>
#include <Eigen/SparseLU>
#include <algorithm>
#include <cmath>
#include <functional>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gpr/linalg/SafeMath.h"

// Spectral-element discretisation of the periodic fluctuation operator
//
//   J = -d^2/dtau^2 + H(tau)   on [0, period),  mass-weighted, hbar = 1,
//
// in continuous Lagrange bases on the Gauss-Lobatto-Legendre nodes of each
// element. Collocated Gauss-Lobatto quadrature makes the mass and potential
// blocks diagonal in the node index, so H is needed only at the nodes. The
// element boundaries are free: put a few long elements where H is flat (the
// dwell near a well) and short ones on the kinks, and the number of native
// Hessians follows the kink width rather than the period.
//
// The discrete pencil (J, M) converges to the continuum operator, and the
// ratio of two pencils on one mesh converges to the ratio of functional
// determinants, the mesh cancelling. A time-translation zero mode u of J is
// removed by bordering:
//
//   det [[J, M u], [u^T M, 0]] = -det(M) (u^T M u) det'(J, M),
//
// with det' the product of the remaining generalised eigenvalues.
namespace gpr::quantum::elementfluct {
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
using Sparse = Eigen::SparseMatrix<double>;

// Gauss-Lobatto-Legendre nodes, weights and the nodal derivative matrix on [-1,
// 1].
struct Lobatto {
    Vector nodes, weights;
    Matrix derivative;  // derivative(i, j) = l_j'(x_i)
};

inline void legendre(int order, double x, double& p, double& dp)
{
    double p0 = 1, p1 = x;
    if (order == 0) {
        p = 1;
        dp = 0;
        return;
    }
    for (int n = 2; n <= order; ++n) {
        const double dn = static_cast<double>(n);
        const double pn = ((2.0 * dn - 1.0) * x * p1 - (dn - 1.0) * p0) / dn;
        p0 = p1;
        p1 = pn;
    }
    p = p1;
    const double den = x * x - 1.0;
    const double ord = static_cast<double>(order);
    if (den == 0.0) {
        // P_n'(1) = n(n+1)/2, P_n'(-1) = (-1)^(n+1) * n(n+1)/2.
        const double endpoint = 0.5 * ord * (ord + 1.0);
        dp = (x >= 0.0) ? endpoint : ((order % 2 == 0) ? -endpoint : endpoint);
        return;
    }
    dp = ord * (x * p1 - p0) / den;
}

inline Lobatto lobatto(int order)
{
    if (order > 2147483646)
        throw std::invalid_argument("Element order is out of range");
    if (order < 1)
        throw std::invalid_argument("Element order must be at least 1");
    Lobatto rule;
    rule.nodes.resize(order + 1);
    rule.weights.resize(order + 1);
    rule.nodes(0) = -1;
    rule.nodes(order) = 1;
    Vector value(order + 1);
    for (int i = 1; i < order; ++i) {
        // Interior nodes are the roots of P_order'; Newton from the Chebyshev
        // guess with P'' from the Legendre equation.
        double x = -gpr::safemath::cospi(static_cast<double>(i) /
                                         static_cast<double>(order));
        for (int it = 0; it < 100; ++it) {
            if (!(std::abs(x) < 1.0) || !std::isfinite(x)) break;
            double p, dp;
            legendre(order, x, p, dp);
            const double den = 1.0 - x * x;
            if (!(den > 0.0) || !std::isfinite(dp)) break;
            const double ord = static_cast<double>(order);
            const double d2p = (2.0 * x * dp - ord * (ord + 1.0) * p) / den;
            if (!(d2p != 0.0) || !std::isfinite(d2p)) break;
            const double step = dp / d2p;
            if (!std::isfinite(step)) break;
            x -= step;
            if (std::abs(step) < 1e-15) break;
        }
        if (!std::isfinite(x) || !(std::abs(x) < 1.0)) {
            x = -gpr::safemath::cospi(static_cast<double>(i) /
                                      static_cast<double>(order));
        }
        rule.nodes(i) = x;
    }
    for (int i = 0; i <= order; ++i) {
        double p, dp;
        if (i == 0 || i == order)
            p = (i == 0 && order % 2 == 1) ? -1. : 1.;
        else
            legendre(order, rule.nodes(i), p, dp);
        value(i) = p;
        const double ord_w = static_cast<double>(order);
        const double pp = p * p;
        const double weight = 2.0 / (ord_w * (ord_w + 1.0) * pp);
        if (!(pp > 0.0) || !std::isfinite(weight))
            throw std::runtime_error("Lobatto weight is undefined");
        rule.weights(i) = weight;
    }
    rule.derivative = Matrix::Zero(order + 1, order + 1);
    const double ord = static_cast<double>(order);
    for (int i = 0; i <= order; ++i)
        for (int j = 0; j <= order; ++j)
            if (i != j) {
                const double gap = rule.nodes(i) - rule.nodes(j);
                const double denom = value(j) * gap;
                if (!(denom != 0.0) || !std::isfinite(denom) ||
                    !std::isfinite(value(i)))
                    throw std::runtime_error("Lobatto derivative is undefined");
                rule.derivative(i, j) = value(i) / denom;
            }
    rule.derivative(0, 0) = -ord * (ord + 1.0) / 4.0;
    rule.derivative(order, order) = ord * (ord + 1.0) / 4.0;
    return rule;
}

// A periodic mesh: element boundaries 0 = t_0 < ... < t_E = period, one order.
struct Mesh {
    std::vector<double> boundaries;
    int order = 8;
    double period() const
    {
        if (boundaries.empty())
            throw std::invalid_argument("Mesh has no boundaries");
        return boundaries.back();
    }
    Eigen::Index elements() const
    {
        if (boundaries.empty()) return 0;
        return static_cast<Eigen::Index>(boundaries.size()) - 1;
    }
    Eigen::Index nodes() const
    {
        return elements() * order;
    }
};

inline Mesh uniformMesh(double period, Eigen::Index elements, int order)
{
    if (!(period > 0) || elements < 1)
        throw std::invalid_argument("Positive period and elements required");
    Mesh mesh;
    mesh.order = order;
    for (Eigen::Index e = 0; e <= elements; ++e)
        mesh.boundaries.push_back(period * static_cast<double>(e) / elements);
    return mesh;
}

// Element boundaries graded towards the given kink centres: inside each window
// of half-width `window` around a centre the elements have length `fine`, and
// the rest of the period is covered by elements no longer than `coarse`.
inline Mesh kinkMesh(double period, const std::vector<double>& centres,
                     double window, double fine, double coarse, int order)
{
    if (!(period > 0) || !(window > 0) || !(fine > 0) || !(coarse >= fine) ||
        centres.empty())
        throw std::invalid_argument(
            "Positive period, window and element lengths required");
    std::vector<std::pair<double, double>>
        intervals;  // fine windows, sorted, unwrapped
    for (double c: centres) {
        if (!std::isfinite(c))
            throw std::invalid_argument("Kink centre must be finite");
        double a = std::fmod(c - window, period);
        if (!std::isfinite(a))
            throw std::invalid_argument("Kink centre must be finite");
        if (a < 0) a += period;
        if (!(a < period)) a = 0.0;
        double b = a + 2 * window;
        if (b > period) {
            double wrapped = b - period;
            if (wrapped > period) wrapped = period;
            intervals.push_back({a, period});
            intervals.push_back({0, wrapped});
        } else {
            intervals.push_back({a, b});
        }
    }
    std::sort(intervals.begin(), intervals.end());
    std::vector<double> cuts{0};
    double cursor = 0;
    const auto fill = [&](double to, double length) {
        const double span = to - cursor;
        if (span <= 0) return;
        const double pieces = std::ceil(span / length - 1e-12);
        if (!std::isfinite(pieces) || pieces > 2.0e9)
            throw std::invalid_argument(
                "Element length does not cover the span");
        if (!(pieces >= 1.0)) {
            cursor = to;
            return;
        }
        const auto n = static_cast<Eigen::Index>(pieces);
        for (Eigen::Index i = 1; i <= n; ++i)
            cuts.push_back(cursor + span * static_cast<double>(i) / n);
        cursor = to;
    };
    for (const auto& [a, b]: intervals) {
        if (b <= cursor) continue;
        fill(std::max(a, cursor), coarse);
        fill(b, fine);
    }
    fill(period, coarse);
    Mesh mesh;
    mesh.order = order;
    mesh.boundaries = cuts;
    return mesh;
}

// Node times and lumped masses of a mesh, global node g = e * order + i (mod
// nodes).
struct Nodes {
    Vector tau, mass;
};

inline Nodes meshNodes(const Mesh& mesh)
{
    const Lobatto rule = lobatto(mesh.order);
    const Eigen::Index n = mesh.nodes();
    Nodes out{Vector::Zero(n), Vector::Zero(n)};
    for (Eigen::Index e = 0; e < mesh.elements(); ++e) {
        const double a = mesh.boundaries[e], b = mesh.boundaries[e + 1],
                     jac = (b - a) / 2;
        for (int i = 0; i <= mesh.order; ++i) {
            const Eigen::Index g = (e * mesh.order + i) % n;
            if (i < mesh.order) out.tau(g) = a + jac * (rule.nodes(i) + 1);
            out.mass(g) += rule.weights(i) * jac;
        }
    }
    return out;
}

// The pencil (J, M) of dimension nodes * d. curvature(g) is H at node g (d x d,
// symmetric).
struct Pencil {
    Sparse operatorMatrix, mass;
    Eigen::Index dimension = 0;
};

inline Pencil assemble(const Mesh& mesh, Eigen::Index d,
                       const std::function<Matrix(Eigen::Index)>& curvature)
{
    if (d < 1 || mesh.elements() < 1 || mesh.order < 1)
        throw std::invalid_argument("Invalid mesh or dimension");
    const Lobatto rule = lobatto(mesh.order);
    const Eigen::Index n = mesh.nodes(), N = n * d;
    const Nodes nodes = meshNodes(mesh);
    std::vector<Eigen::Triplet<double>> jt, mt;
    for (Eigen::Index e = 0; e < mesh.elements(); ++e) {
        const double jac = (mesh.boundaries[e + 1] - mesh.boundaries[e]) / 2;
        if (!(jac > 0))
            throw std::invalid_argument("Element boundaries must increase");
        // Stiffness: sum_q w_q l_i'(x_q) l_j'(x_q) / jac.
        const Matrix stiffness = rule.derivative.transpose() *
                                 rule.weights.asDiagonal() * rule.derivative /
                                 jac;
        for (int i = 0; i <= mesh.order; ++i)
            for (int j = 0; j <= mesh.order; ++j) {
                const Eigen::Index gi = (e * mesh.order + i) % n,
                                   gj = (e * mesh.order + j) % n;
                for (Eigen::Index a = 0; a < d; ++a)
                    jt.emplace_back(gi * d + a, gj * d + a, stiffness(i, j));
            }
    }
    for (Eigen::Index g = 0; g < n; ++g) {
        const Matrix h = curvature(g);
        if (h.rows() != d || h.cols() != d || !h.allFinite())
            throw std::invalid_argument("Finite d x d curvature required");
        for (Eigen::Index a = 0; a < d; ++a) {
            mt.emplace_back(g * d + a, g * d + a, nodes.mass(g));
            for (Eigen::Index b = 0; b < d; ++b)
                jt.emplace_back(g * d + a, g * d + b,
                                nodes.mass(g) * .5 * (h(a, b) + h(b, a)));
        }
    }
    Pencil p;
    p.dimension = N;
    p.operatorMatrix.resize(N, N);
    p.operatorMatrix.setFromTriplets(jt.begin(), jt.end());
    p.mass.resize(N, N);
    p.mass.setFromTriplets(mt.begin(), mt.end());
    return p;
}

struct LogDet {
    double logAbs = 0;
    Eigen::Index negative = 0;  // count of negative generalised eigenvalues
};

// log |det J| and the inertia of J; M is positive diagonal so the pencil has
// the same inertia.
inline LogDet logDeterminant(const Sparse& J)
{
    Eigen::SimplicialLDLT<Sparse> ldlt(J);
    if (ldlt.info() != Eigen::Success)
        throw std::runtime_error("Fluctuation factorisation failed");
    LogDet out;
    const Vector D = ldlt.vectorD();
    for (Eigen::Index i = 0; i < D.size(); ++i) {
        if (!(D(i) != 0) || !std::isfinite(D(i)))
            throw std::domain_error("Singular fluctuation operator");
        out.logAbs += std::log(std::abs(D(i)));
        if (D(i) < 0) ++out.negative;
    }
    return out;
}

// The discrete spectrum has finitely many modes and its high ones sit away from
// the continuum, so a ratio of discrete determinants differs from the
// functional ratio by a tail. To first order in dH = H - H_R the ratio is
// tr(J_R^-1 M dH); its continuum value uses the exact periodic Green's
// function of a constant positive H_R, diagonal coth(beta w / 2) / (2 w) in
// each eigenmode of H_R. This returns that continuum term minus the discrete
// one, so adding it to a discrete log ratio leaves an error second order in dH
// and confined to the unresolved modes.
inline double tailCorrection(
    const Mesh& mesh, const Matrix& reference,
    const std::function<Matrix(Eigen::Index)>& curvature)
{
    const Eigen::Index d = reference.rows();
    if (d < 1 || reference.cols() != d || !reference.allFinite())
        throw std::invalid_argument(
            "Finite square reference curvature required");
    Eigen::SelfAdjointEigenSolver<Matrix> modes(
        .5 * (reference + reference.transpose()));
    if (modes.info() != Eigen::Success || !(modes.eigenvalues().minCoeff() > 0))
        throw std::domain_error("A positive reference curvature is required");
    const double beta = mesh.period();
    if (!(beta > 0.0) || !std::isfinite(beta))
        throw std::invalid_argument("Positive period required");
    const Nodes nodes = meshNodes(mesh);
    const Eigen::Index n = nodes.tau.size();
    std::vector<Matrix> delta(n);
    for (Eigen::Index g = 0; g < n; ++g) {
        const Matrix h = curvature(g);
        if (h.rows() != d || h.cols() != d || !h.allFinite())
            throw std::invalid_argument("Finite d x d curvature required");
        delta[g] = h - reference;
    }
    double correction = 0;
    for (Eigen::Index a = 0; a < d; ++a) {
        const double w2 = modes.eigenvalues()(a), w = std::sqrt(w2);
        const Vector v = modes.eigenvectors().col(a);
        const double th = std::tanh(0.5 * beta * w);
        double denom = (2.0 * w) * th;
        // 2*w*tanh(beta*w/2) underflows to 0 before beta*w*w does.
        if (denom == 0.0) denom = beta * w2;
        if (!(denom > 0.0) || !std::isfinite(denom))
            throw std::domain_error("Continuum kernel denominator vanished");
        const double continuum = 1.0 / denom;
        const Pencil scalar = assemble(
            mesh, 1, [&](Eigen::Index) { return Matrix::Constant(1, 1, w2); });
        Eigen::SimplicialLDLT<Sparse> ldlt(scalar.operatorMatrix);
        if (ldlt.info() != Eigen::Success)
            throw std::runtime_error("Reference factorisation failed");
        Vector unit = Vector::Zero(n);
        for (Eigen::Index g = 0; g < n; ++g) {
            unit(g) = 1;
            const double discrete = ldlt.solve(unit)(g);
            unit(g) = 0;
            correction +=
                nodes.mass(g) * (continuum - discrete) * v.dot(delta[g] * v);
        }
    }
    return correction;
}

// log det(J) / det(J_R) on one mesh with the first-order tail restored.
inline double logRatio(const Mesh& mesh, Eigen::Index d,
                       const std::function<Matrix(Eigen::Index)>& curvature,
                       const Matrix& reference)
{
    const Pencil p = assemble(mesh, d, curvature);
    const Pencil r = assemble(mesh, d, [&](Eigen::Index) { return reference; });
    return logDeterminant(p.operatorMatrix).logAbs -
           logDeterminant(r.operatorMatrix).logAbs +
           tailCorrection(mesh, reference, curvature);
}

// log |det'(J, M)| with the zero mode u removed by bordering, minus log det(M),
// and B = u^T M u, the mass-weighted norm the zero-mode factor needs.
struct PrimedLogDet {
    double logAbs =
        0;  // log |det'(J, M)| + log det(M)  (det M cancels in a ratio)
    double norm = 0;  // u^T M u
};

inline PrimedLogDet primedLogDeterminant(const Pencil& p, const Vector& u)
{
    if (u.size() != p.dimension || !(u.norm() > 0))
        throw std::invalid_argument("Zero mode of the pencil's size required");
    const Vector mu = p.mass * u;
    const Eigen::Index N = p.dimension;
    std::vector<Eigen::Triplet<double>> t;
    t.reserve(p.operatorMatrix.nonZeros() + 2 * N);
    for (Eigen::Index k = 0; k < p.operatorMatrix.outerSize(); ++k)
        for (Sparse::InnerIterator it(p.operatorMatrix, k); it; ++it)
            t.emplace_back(it.row(), it.col(), it.value());
    for (Eigen::Index i = 0; i < N; ++i)
        if (mu(i) != 0) {
            t.emplace_back(i, N, mu(i));
            t.emplace_back(N, i, mu(i));
        }
    Sparse bordered(N + 1, N + 1);
    bordered.setFromTriplets(t.begin(), t.end());
    Eigen::SparseLU<Sparse> lu;
    lu.analyzePattern(bordered);
    lu.factorize(bordered);
    if (lu.info() != Eigen::Success)
        throw std::runtime_error("Bordered fluctuation factorisation failed");
    PrimedLogDet out;
    out.norm = u.dot(mu);
    if (!(out.norm > 0.0) || !std::isfinite(out.norm))
        throw std::domain_error("Zero mode mass norm must be positive");
    out.logAbs = lu.logAbsDeterminant() - std::log(out.norm);
    return out;
}

// Fredholm form of the same ratio. With dH = H - H_R and the pencil of a
// constant positive reference H_R,
//
//   det J / det J_R = det(I + J_R^-1 M dH),
//
// an identity for the discrete matrices. The columns where dH vanishes are the
// identity, so the determinant reduces to the support of dH: the native
// Hessian is needed only where the orbit leaves the reference, and the ratio
// is computed directly instead of as a difference of two large logarithms.
// In the eigenbasis of H_R the pencil splits into scalar pencils, and J_R^-1 is
// needed only between support nodes, from one sparse solve per node and mode.
// The first-order tail of tailCorrection restores the continuum as for the
// pencil. periodicKernel is the continuum Green's function of one mode,
//
//   g(t) = [exp(-w t) + exp(-w (beta - t))] / (2 w (1 - exp(-beta w))),
//
// t the periodic separation; its diagonal is the tail correction's continuum
// term. Used directly as a Nystrom kernel it converges only at second order,
// from its corner at t = 0.
inline double periodicKernel(double w, double period, double separation)
{
    if (!(w > 0.0) || !(period > 0.0) || !std::isfinite(w) ||
        !std::isfinite(period) || !std::isfinite(separation))
        throw std::invalid_argument(
            "periodicKernel needs a positive frequency and period");
    double t = std::fmod(std::abs(separation), period);
    if (!std::isfinite(t) || t < 0.0) t = 0.0;
    const double bw = period * w;
    double decay = -std::expm1(-bw);
    if (decay == 0.0) decay = bw;
    double denom = (2.0 * w) * decay;
    if (denom == 0.0) denom = (2.0 * period) * (w * w);
    if (!(denom > 0.0) || !std::isfinite(denom))
        throw std::domain_error("periodicKernel denominator vanished");
    return (std::exp(-w * t) + std::exp(-w * (period - t))) / denom;
}

struct FredholmRatio {
    double logAbs =
        0;  // log |det J / det J_R|, or log |det' J / det J_R| with a zero mode
    int sign = 1;
    double norm = 0;  // u^T M u when a zero mode is bordered
};

// support lists the nodes where dH is nonzero; curvature(g) is H at those
// nodes. With a zero mode u over every node (d per node), the mode is removed
// by the bordering of primedLogDeterminant, carried through the factor J_R.
inline FredholmRatio fredholmLogRatio(
    const Mesh& mesh, Eigen::Index d, const std::vector<Eigen::Index>& support,
    const std::function<Matrix(Eigen::Index)>& curvature,
    const Matrix& reference, const Vector& zeroMode = Vector())
{
    if (d < 1 || reference.rows() != d || reference.cols() != d ||
        support.empty())
        throw std::invalid_argument(
            "A d x d reference and a nonempty support are required");
    const Matrix href = 0.5 * (reference + reference.transpose());
    Eigen::SelfAdjointEigenSolver<Matrix> modes(href);
    if (modes.info() != Eigen::Success || !(modes.eigenvalues().minCoeff() > 0))
        throw std::domain_error("A positive reference curvature is required");
    const Matrix& R = modes.eigenvectors();
    const Nodes nodes = meshNodes(mesh);
    const Eigen::Index n = nodes.tau.size(),
                       s = static_cast<Eigen::Index>(support.size()), S = s * d;
    const bool primed = zeroMode.size() != 0;
    if (primed && zeroMode.size() != n * d)
        throw std::invalid_argument("A zero mode over every node is required");
    std::vector<char> inSupport(n, 0);
    for (Eigen::Index g: support) {
        if (g < 0 || g >= n || inSupport[g])
            throw std::invalid_argument(
                "Support nodes must be distinct mesh nodes");
        inSupport[g] = 1;
    }
    // Scaled perturbation m_g R^T dH_g R on the support, in reference modes.
    std::vector<Matrix> weighted(s);
    for (Eigen::Index i = 0; i < s; ++i) {
        const Matrix h = curvature(support[i]);
        if (h.rows() != d || h.cols() != d || !h.allFinite())
            throw std::invalid_argument("Finite d x d curvature required");
        weighted[i] = nodes.mass(support[i]) *
                      (R.transpose() * (.5 * (h + h.transpose()) - href) * R);
    }
    // columns[a] holds J_a^-1 e_g for every support node g, scalar pencil of
    // mode a.
    std::vector<Matrix> columns(d, Matrix(n, s));
    std::vector<Eigen::SimplicialLDLT<Sparse>> scalar(d);
    for (Eigen::Index a = 0; a < d; ++a) {
        const double w2 = modes.eigenvalues()(a);
        scalar[a].compute(assemble(mesh, 1, [&](Eigen::Index) {
                              return Matrix::Constant(1, 1, w2);
                          }).operatorMatrix);
        if (scalar[a].info() != Eigen::Success)
            throw std::runtime_error("Reference factorisation failed");
        Vector unit = Vector::Zero(n);
        for (Eigen::Index j = 0; j < s; ++j) {
            unit(support[j]) = 1;
            columns[a].col(j) = scalar[a].solve(unit);
            unit(support[j]) = 0;
        }
    }
    const Eigen::Index N = primed ? S + 1 : S;
    Matrix A = Matrix::Identity(N, N);
    for (Eigen::Index i = 0; i < s; ++i)
        for (Eigen::Index j = 0; j < s; ++j)
            for (Eigen::Index a = 0; a < d; ++a)
                A.block(i * d + a, j * d, 1, d) +=
                    columns[a](support[i], j) * weighted[j].row(a);
    FredholmRatio out;
    if (primed) {
        // Bordered [[I + G M dH, G M u], [u^T M, 0]] with G = J_R^-1 and the
        // off-support identity rows eliminated: the last row gains
        // -u_o^T M_o (G M dH)_oS and the corner becomes -u_o^T M_o (G M u)_o.
        std::vector<Vector> modeU(d, Vector(n)), gmu(d);
        for (Eigen::Index g = 0; g < n; ++g) {
            const Vector r = R.transpose() * zeroMode.segment(g * d, d);
            for (Eigen::Index a = 0; a < d; ++a)
                modeU[a](g) = r(a);
        }
        for (Eigen::Index a = 0; a < d; ++a)
            gmu[a] = scalar[a].solve(Vector(nodes.mass.cwiseProduct(modeU[a])));
        A(N - 1, N - 1) = 0;
        for (Eigen::Index i = 0; i < s; ++i)
            for (Eigen::Index a = 0; a < d; ++a) {
                A(i * d + a, N - 1) = gmu[a](support[i]);
                A(N - 1, i * d + a) =
                    nodes.mass(support[i]) * modeU[a](support[i]);
            }
        for (Eigen::Index a = 0; a < d; ++a) {
            Vector offMass = nodes.mass.cwiseProduct(modeU[a]);
            for (Eigen::Index g: support)
                offMass(g) = 0;
            // (u_o^T M_o G) restricted to the support columns, mode a.
            const Vector reach = columns[a].transpose() * offMass;
            for (Eigen::Index j = 0; j < s; ++j)
                A.block(N - 1, j * d, 1, d) -= reach(j) * weighted[j].row(a);
            A(N - 1, N - 1) -= offMass.dot(gmu[a]);
        }
        for (Eigen::Index g = 0; g < n; ++g)
            out.norm +=
                nodes.mass(g) * zeroMode.segment(g * d, d).squaredNorm();
    }
    Eigen::PartialPivLU<Matrix> lu(A);
    const Matrix& U = lu.matrixLU();
    out.sign = lu.permutationP().determinant() > 0 ? 1 : -1;
    for (Eigen::Index i = 0; i < N; ++i) {
        if (!(U(i, i) != 0.0) || !std::isfinite(U(i, i)))
            throw std::domain_error("Singular Fredholm matrix");
        out.logAbs += std::log(std::abs(U(i, i)));
        if (U(i, i) < 0) out.sign = -out.sign;
    }
    if (primed) {
        if (!(out.norm > 0.0) || !std::isfinite(out.norm))
            throw std::domain_error("Zero mode mass norm must be positive");
        out.logAbs -= std::log(out.norm);
        out.sign = -out.sign;
    }
    return out;
}
}  // namespace gpr::quantum::elementfluct
