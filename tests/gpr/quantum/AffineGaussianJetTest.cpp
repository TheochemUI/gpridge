#include <Eigen/QR>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

#include "gpr/quantum/AffineGaussianJet.h"
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
using gpr::quantum::AffineGaussianJet;
struct Dense {
    M sites;
    V alpha;
    Eigen::LLT<M> factor;
    double length2, variance, nlml;
    Dense(const M& x, const V& e, const M& g, double length, double signal,
          double noise)
        : sites(x), length2(length * length), variance(signal)
    {
        const auto n = x.rows(), d = x.cols(), size = n * (d + 1);
        M covariance(size, size);
        V y(size);
        for (Eigen::Index i = 0; i < n; ++i) {
            y[i * (d + 1)] = e[i];
            y.segment(i * (d + 1) + 1, d) = g.row(i).transpose();
            for (Eigen::Index j = 0; j < n; ++j) {
                const V delta = (x.row(i) - x.row(j)).transpose();
                const double k =
                    signal * std::exp(-delta.squaredNorm() / (2 * length2));
                covariance(i * (d + 1), j * (d + 1)) = k;
                for (Eigen::Index a = 0; a < d; ++a) {
                    covariance(i * (d + 1) + 1 + a, j * (d + 1)) =
                        -delta[a] * k / length2;
                    covariance(i * (d + 1), j * (d + 1) + 1 + a) =
                        delta[a] * k / length2;
                    for (Eigen::Index b = 0; b < d; ++b)
                        covariance(i * (d + 1) + 1 + a, j * (d + 1) + 1 + b) =
                            k * ((a == b ? 1. / length2 : 0.) -
                                 delta[a] * delta[b] / (length2 * length2));
                }
            }
        }
        covariance.diagonal().array() += noise;
        factor.compute(covariance);
        if (factor.info() != Eigen::Success)
            throw std::runtime_error("Independent dense covariance fails");
        alpha = factor.solve(y);
        const M lower = factor.matrixL();
        nlml = .5 * (y.dot(alpha) + 2 * lower.diagonal().array().log().sum() +
                     size * std::log(2 * std::acos(-1.)));
    }
    AffineGaussianJet::Prediction predict(const V& x) const
    {
        const auto n = sites.rows(), d = sites.cols();
        AffineGaussianJet::Prediction p;
        p.gradient = V::Zero(d);
        p.hessian = M::Zero(d, d);
        V cross(n * (d + 1));
        M derivatives(d, cross.size());
        for (Eigen::Index i = 0; i < n; ++i) {
            const V delta = x - sites.row(i).transpose();
            const double k =
                variance * std::exp(-delta.squaredNorm() / (2 * length2));
            const V b = alpha.segment(i * (d + 1) + 1, d);
            const double v = alpha[i * (d + 1)] + delta.dot(b) / length2;
            p.energy += k * v;
            p.gradient += k * (b - delta * v) / length2;
            p.hessian += k * ((delta * delta.transpose() / (length2 * length2) -
                               M::Identity(d, d) / length2) *
                                  v -
                              (delta * b.transpose() + b * delta.transpose()) /
                                  (length2 * length2));
            cross[i * (d + 1)] = k;
            cross.segment(i * (d + 1) + 1, d) = k * delta / length2;
            derivatives.col(i * (d + 1)) = -k * delta / length2;
            derivatives.block(0, i * (d + 1) + 1, d, d) =
                k * (M::Identity(d, d) / length2 -
                     delta * delta.transpose() / (length2 * length2));
        }
        p.energyVariance = variance - cross.dot(factor.solve(cross));
        const M response = factor.solve(derivatives.transpose());
        p.gradientVariance.resize(d);
        for (Eigen::Index j = 0; j < d; ++j)
            p.gradientVariance[j] =
                variance / length2 - derivatives.row(j).dot(response.col(j));
        return p;
    }
};
int main()
{
    try {
        std::cout << std::setprecision(15)
                  << "dimension,sites,span,tangent_factor,normal_factor,dense_"
                     "factor,mean_error,covariance_error,likelihood_error\n";
        for (const auto dims: std::vector<std::array<int, 3>>{{3, 1, 0},
                                                              {7, 5, 2},
                                                              {11, 8, 3},
                                                              {135, 18, 3},
                                                              {135, 18, 17}}) {
            const int d = dims[0], n = dims[1], r = dims[2];
            M trial(d, std::max(1, r));
            for (int i = 0; i < d; ++i)
                for (int j = 0; j < std::max(1, r); ++j)
                    trial(i, j) = std::sin((i + 1.) * (j + 2.)) +
                                  .2 * std::cos(i + 2 * j + .3);
            M x(n, d);
            if (r == 0) {
                // Identity(d, 0) has no storage. Multiplying by it offsets
                // null.
                x.setZero();
            } else {
                const Eigen::HouseholderQR<M> qr(trial);
                const M basis = (qr.householderQ() * M::Identity(d, r)).eval();
                for (int i = 0; i < n; ++i) {
                    V coordinate(r);
                    for (int j = 0; j < r; ++j)
                        coordinate[j] =
                            .4 * std::sin((i + 1.) * (j + 1.) + .3 * j);
                    x.row(i) = (basis * coordinate).transpose();
                }
            }
            V energy(n);
            M gradients(n, d);
            for (int i = 0; i < n; ++i) {
                energy[i] = .4 * x.row(i).squaredNorm() +
                            .03 * std::sin(x.row(i).sum());
                gradients.row(i) =
                    .8 * x.row(i).array() + .03 * std::cos(x.row(i).sum());
            }
            const double length = .8, variance = 1.3, noise = 1e-4;
            const AffineGaussianJet split(x, energy, gradients, length,
                                          variance, noise, noise);
            const Dense dense(x, energy, gradients, length, variance, noise);
            if (split.spanDimension() != r)
                throw std::runtime_error("Training span has the wrong rank");
            double meanError = 0, covarianceError = 0;
            for (int probe = 0; probe < 3; ++probe) {
                V query = x.row(probe % n).transpose();
                if (probe)
                    for (int i = 0; i < d; ++i)
                        query[i] += .03 * std::sin(i + probe + .7);
                const auto a = split.predict(query), b = dense.predict(query);
                meanError = std::max({meanError, std::abs(a.energy - b.energy),
                                      (a.gradient - b.gradient).norm(),
                                      (a.hessian - b.hessian).norm()});
                covarianceError = std::max(
                    {covarianceError,
                     std::abs(a.energyVariance - b.energyVariance),
                     (a.gradientVariance - b.gradientVariance).norm()});
                if (a.energyVariance < -1e-10 ||
                    a.gradientVariance.minCoeff() < -1e-10)
                    throw std::runtime_error(
                        "Posterior marginal variance is negative");
                V direction = V::LinSpaced(d, .1, .4);
                direction.normalize();
                const double h = 1e-5;
                const auto plus = split.predict(query + h * direction, false),
                           minus = split.predict(query - h * direction, false);
                if (std::abs((plus.energy - minus.energy) / (2 * h) -
                             a.gradient.dot(direction)) > 1e-7 ||
                    ((plus.gradient - minus.gradient) / (2 * h) -
                     a.hessian * direction)
                            .norm() > 1e-7)
                    throw std::runtime_error(
                        "Independent directional derivative check fails");
            }
            const double likelihood =
                std::abs(split.negativeLogLikelihood() - dense.nlml);
            std::cout << d << ',' << n << ',' << r << ','
                      << split.tangentFactorDimension() << ','
                      << split.normalFactorDimension() << ',' << n * (d + 1)
                      << ',' << meanError << ',' << covarianceError << ','
                      << likelihood << '\n';
            if (meanError > 1e-7 || covarianceError > 1e-7 ||
                likelihood > 1e-7 * std::max(1., std::abs(dense.nlml)))
                throw std::runtime_error(
                    "Affine factorization differs from the independent full "
                    "energy-gradient posterior");
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
