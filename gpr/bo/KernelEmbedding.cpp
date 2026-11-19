// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "gpr/bo/KernelEmbedding.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "gpr/bo/StationaryKernel.h"

namespace gpr::bo {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

enum class Factor { SE, M32, M52 };

struct Jet1 {
    double v;
    double d1;
    double d2;
};

/// Unit-variance factor psi(d) and its first two derivatives in the signed
/// difference d = x - y.
Jet1 factorJet(Factor factor, double ell, double d)
{
    const double ell2 = ell * ell;
    switch (factor) {
        case Factor::SE: {
            const double u = d / ell;
            const double e = std::exp(-0.5 * u * u);
            return {e, -(u / ell) * e, (u * u - 1.0) / ell2 * e};
        }
        case Factor::M32: {
            const double a = std::sqrt(3.0) * std::abs(d) / ell;
            const double e = std::exp(-a);
            return {(1.0 + a) * e, -3.0 * d / ell2 * e,
                    3.0 / ell2 * (a - 1.0) * e};
        }
        case Factor::M52: {
            const double a = std::sqrt(5.0) * std::abs(d) / ell;
            const double e = std::exp(-a);
            return {(1.0 + a + a * a / 3.0) * e,
                    -5.0 / (3.0 * ell2) * d * (1.0 + a) * e,
                    5.0 / (3.0 * ell2) * (a * a - a - 1.0) * e};
        }
    }
    throw std::invalid_argument("unknown kernel factor");
}

double boxMean0(Factor factor, double ell, double x, double a, double b)
{
    switch (factor) {
        case Factor::SE:
            return kernelMean1D(SquaredExponential(1.0), x, a, b, ell);
        case Factor::M32:
            return kernelMean1D(Matern32(1.0), x, a, b, ell);
        case Factor::M52:
            return kernelMean1D(Matern52(1.0), x, a, b, ell);
    }
    throw std::invalid_argument("unknown kernel factor");
}

/// d/dx int_a^b psi(|s - x|) ds = psi(a - x) - psi(b - x).
double boxMean1(Factor factor, double ell, double x, double a, double b)
{
    return factorJet(factor, ell, a - x).v - factorJet(factor, ell, b - x).v;
}

double boxDouble(Factor factor, double ell, double a, double b)
{
    switch (factor) {
        case Factor::SE:
            return kernelDoubleIntegral1D(SquaredExponential(1.0), a, b, ell);
        case Factor::M32:
            return kernelDoubleIntegral1D(Matern32(1.0), a, b, ell);
        case Factor::M52:
            return kernelDoubleIntegral1D(Matern52(1.0), a, b, ell);
    }
    throw std::invalid_argument("unknown kernel factor");
}

/// int_a^b int_c^d psi(|s - t|) dt ds, with the same primitive as the
/// cumulative integrals of the value-only model.
double boxCross(Factor factor, double ell, double a, double b, double c,
                double d)
{
    const auto primitive = [&](double distance) {
        return 0.5 * boxDouble(factor, ell, 0.0, std::abs(distance));
    };
    return primitive(d - a) - primitive(c - a) - primitive(d - b) +
           primitive(c - b);
}

/// Laplace continued-fraction depth that reaches machine epsilon at y = 2.
/// The truncation error at order N decays like exp(-2 y sqrt(2 N)).
int continuedFractionTerms()
{
    static const int terms = static_cast<int>(std::ceil(
        0.5 * std::pow(-std::log(std::numeric_limits<double>::epsilon()) / 4.0,
                       2.0)));
    return terms;
}

/// exp(y^2) erfc(y) for y >= 0.
double erfcxNonNegative(double y)
{
    if (y < 2.0) {
        return std::exp(y * y) * std::erfc(y);
    }
    // Laplace continued fraction erfcx(y) = 1/sqrt(pi) /(y + (1/2)/(y +
    // 1/(y + (3/2)/(y + ...)))), evaluated backward.
    double tail = y;
    for (int k = continuedFractionTerms(); k >= 1; --k) {
        tail = y + 0.5 * k / tail;
    }
    return 1.0 / (std::sqrt(kPi) * tail);
}

/// J_k^+(x) = int_0^inf t^k e^(-beta t) p(x + t) dt for k <= kmax, with p the
/// N(m, s2) density. Returns the density at x in `density`.
void halfLineMoments(double x, double m, double s2, double beta, int kmax,
                     double* moments, double& density)
{
    const double s = std::sqrt(s2);
    const double c = x - m;
    const double z = c / s + beta * s;
    const double gaussian = std::exp(-0.5 * c * c / s2);
    density = gaussian / (s * std::sqrt(2.0 * kPi));
    const double root_half = std::sqrt(0.5);
    if (z >= 0.0) {
        moments[0] = gaussian * 0.5 * erfcxNonNegative(z * root_half);
    } else {
        moments[0] = std::exp(beta * c + 0.5 * beta * beta * s2) * 0.5 *
                     std::erfc(z * root_half);
    }
    // With t = s w, J_k = p(x) s^(k+1) M_k(z) for M_k(z) = int w^k
    // exp(-z w - w^2 / 2) dw. For z >= 2 sqrt(2) the forward three-term
    // recurrence below loses a factor z^2 to cancellation (M_1 = 1 - z M_0 with
    // z M_0 near one). The continued fraction M_0 = 1/(z + T_1), T_j = j / (z +
    // T_{j+1}), gives M_k = M_0 T_1 ... T_k without any subtraction.
    if (kmax >= 1 && z * root_half >= 2.0) {
        double tail = 0.0;
        double ratio[3] = {1.0, 0.0, 0.0};
        for (int j = continuedFractionTerms(); j >= 1; --j) {
            tail = j / (z + tail);
            if (j <= kmax) {
                ratio[j] = tail;
            }
        }
        double scale = 1.0;
        for (int k = 1; k <= kmax; ++k) {
            scale *= s * ratio[k];
            moments[k] = moments[0] * scale;
        }
        return;
    }
    // Integration by parts and p' = -(u - m) p / s2 give the three-term
    // recurrence J_{n+1} = s2 (n J_{n-1} + [n = 0] p - beta J_n) - c J_n.
    if (kmax >= 1) {
        moments[1] = s2 * (density - beta * moments[0]) - c * moments[0];
    }
    for (int n = 1; n < kmax; ++n) {
        moments[n + 1] =
            s2 * (n * moments[n - 1] - beta * moments[n]) - c * moments[n];
    }
}

/// Gaussian kernel mean of a Matern factor and its x-derivative, E psi(|U-x|)
/// for U ~ N(m, s2).
double gaussMaternMean(Factor factor, double ell, double x, double m, double s2,
                       double* derivative)
{
    const double beta =
        (factor == Factor::M32 ? std::sqrt(3.0) : std::sqrt(5.0)) / ell;
    const int kmax = factor == Factor::M32 ? 1 : 2;
    const double coefficient[3] = {1.0, beta, beta * beta / 3.0};
    double plus[3] = {0.0, 0.0, 0.0};
    double minus[3] = {0.0, 0.0, 0.0};
    double density = 0.0;
    double density_minus = 0.0;
    halfLineMoments(x, m, s2, beta, kmax, plus, density);
    halfLineMoments(-x, -m, s2, beta, kmax, minus, density_minus);
    double value = 0.0;
    double slope = 0.0;
    for (int k = 0; k <= kmax; ++k) {
        value += coefficient[k] * (plus[k] + minus[k]);
        slope += coefficient[k] * beta * (plus[k] - minus[k]);
        if (k > 0) {
            slope -= coefficient[k] * k * (plus[k - 1] - minus[k - 1]);
        }
    }
    if (derivative != nullptr) {
        *derivative = slope;
    }
    return value;
}

/// E psi(|U - x|) for U ~ N(m, s2) and its derivative in x.
double gaussMean(Factor factor, double ell, double x, double m, double s2,
                 double* derivative)
{
    if (factor == Factor::SE) {
        const double total = ell * ell + s2;
        const double r = x - m;
        const double value =
            ell / std::sqrt(total) * std::exp(-0.5 * r * r / total);
        if (derivative != nullptr) {
            *derivative = -r / total * value;
        }
        return value;
    }
    if (s2 == 0.0) {
        const Jet1 jet = factorJet(factor, ell, x - m);
        if (derivative != nullptr) {
            *derivative = jet.d1;
        }
        return jet.v;
    }
    return gaussMaternMean(factor, ell, x, m, s2, derivative);
}

/// E psi(|U - V|) for independent U, V ~ N(m, s2).
double gaussDouble(Factor factor, double ell, double s2)
{
    if (factor == Factor::SE) {
        return ell / std::sqrt(ell * ell + 2.0 * s2);
    }
    if (s2 == 0.0) {
        return 1.0;
    }
    return gaussMaternMean(factor, ell, 0.0, 0.0, 2.0 * s2, nullptr);
}

Factor factorOf(EmbeddingKernel kernel, int dimension)
{
    switch (kernel) {
        case EmbeddingKernel::SquaredExponential:
            return Factor::SE;
        case EmbeddingKernel::Matern32Product:
            return Factor::M32;
        case EmbeddingKernel::Matern52Product:
            return Factor::M52;
        case EmbeddingKernel::Matern32Radial:
            return dimension == 1 ? Factor::M32 : Factor::SE;
        case EmbeddingKernel::Matern52Radial:
            return dimension == 1 ? Factor::M52 : Factor::SE;
    }
    throw std::invalid_argument("unknown embedding kernel");
}

/// Product of the entries of `values` except entry `skip`, in extended
/// precision to match the value-only model.
long double productExcept(const std::vector<double>& values, int skip)
{
    long double result = 1.0L;
    for (int i = 0; i < static_cast<int>(values.size()); ++i) {
        if (i != skip) {
            result *= static_cast<long double>(values[i]);
        }
    }
    return result;
}

struct ProductMean {
    double value = 0.0;
    Eigen::VectorXd gradient;
};

/// Kernel mean of a product of one-dimensional factors with lengthscales
/// `ell` against a product measure (a box, or a Gaussian with diagonal
/// covariance read from `covariance_diagonal`).
ProductMean productMean(Factor factor, double variance,
                        const Eigen::VectorXd& ell,
                        const EmbeddingMeasure& measure,
                        const Eigen::Ref<const Eigen::VectorXd>& x,
                        bool with_gradient)
{
    const int dimension = static_cast<int>(ell.size());
    std::vector<double> zero(dimension);
    std::vector<double> slope(dimension, 0.0);
    for (int d = 0; d < dimension; ++d) {
        double m0 = 0.0;
        double m1 = 0.0;
        if (measure.isBox()) {
            m0 = boxMean0(factor, ell[d], x[d], measure.lower[d],
                          measure.upper[d]);
            if (with_gradient) {
                m1 = boxMean1(factor, ell[d], x[d], measure.lower[d],
                              measure.upper[d]);
            }
            if (measure.kind == EmbeddingMeasureKind::UniformBox) {
                const double width = measure.upper[d] - measure.lower[d];
                m0 /= width;
                m1 /= width;
            }
        } else {
            m0 = gaussMean(factor, ell[d], x[d], measure.mean[d],
                           measure.covariance(d, d),
                           with_gradient ? &m1 : nullptr);
        }
        zero[d] = m0;
        slope[d] = m1;
    }
    ProductMean result;
    long double value = variance;
    for (int d = 0; d < dimension; ++d) {
        value *= static_cast<long double>(zero[d]);
    }
    result.value = static_cast<double>(value);
    if (with_gradient) {
        result.gradient.resize(dimension);
        for (int d = 0; d < dimension; ++d) {
            long double partial = variance;
            partial *= static_cast<long double>(slope[d]);
            partial *= productExcept(zero, d);
            result.gradient[d] = static_cast<double>(partial);
        }
    }
    return result;
}

double productDouble(Factor factor, double variance, const Eigen::VectorXd& ell,
                     const EmbeddingMeasure& measure)
{
    long double value = variance;
    for (int d = 0; d < static_cast<int>(ell.size()); ++d) {
        double q = 0.0;
        if (measure.isBox()) {
            q = boxDouble(factor, ell[d], measure.lower[d], measure.upper[d]);
            if (measure.kind == EmbeddingMeasureKind::UniformBox) {
                const double width = measure.upper[d] - measure.lower[d];
                q /= width * width;
            }
        } else {
            q = gaussDouble(factor, ell[d], measure.covariance(d, d));
        }
        value *= static_cast<long double>(q);
    }
    return static_cast<double>(value);
}

/// Squared-exponential kernel mean against a Gaussian with full covariance.
/// metric_diagonal holds the squared length scales.
ProductMean seGaussianFull(double variance,
                           const Eigen::VectorXd& metric_diagonal,
                           const EmbeddingMeasure& measure,
                           const Eigen::Ref<const Eigen::VectorXd>& x,
                           bool with_gradient)
{
    const Eigen::MatrixXd total =
        measure.covariance + Eigen::MatrixXd(metric_diagonal.asDiagonal());
    Eigen::LLT<Eigen::MatrixXd> llt(total);
    if (llt.info() != Eigen::Success) {
        throw std::invalid_argument(
            "Gaussian measure covariance plus kernel metric is not positive "
            "definite");
    }
    const Eigen::VectorXd r = x - measure.mean;
    const Eigen::VectorXd solved = llt.solve(r);
    double log_ratio = 0.0;
    for (int d = 0; d < metric_diagonal.size(); ++d) {
        log_ratio +=
            0.5 * std::log(metric_diagonal[d]) - std::log(llt.matrixL()(d, d));
    }
    ProductMean result;
    result.value = variance * std::exp(log_ratio - 0.5 * r.dot(solved));
    if (with_gradient) {
        result.gradient = -solved * result.value;
    }
    return result;
}

double seGaussianFullDouble(double variance,
                            const Eigen::VectorXd& metric_diagonal,
                            const EmbeddingMeasure& measure)
{
    const Eigen::MatrixXd total = measure.covariance * 2.0 +
                                  Eigen::MatrixXd(metric_diagonal.asDiagonal());
    Eigen::LLT<Eigen::MatrixXd> llt(total);
    if (llt.info() != Eigen::Success) {
        throw std::invalid_argument(
            "Gaussian measure covariance plus kernel metric is not positive "
            "definite");
    }
    double log_ratio = 0.0;
    for (int d = 0; d < metric_diagonal.size(); ++d) {
        log_ratio +=
            0.5 * std::log(metric_diagonal[d]) - std::log(llt.matrixL()(d, d));
    }
    return variance * std::exp(log_ratio);
}

}  // namespace

EmbeddingMeasure EmbeddingMeasure::lebesgueBox(Eigen::VectorXd lower,
                                               Eigen::VectorXd upper)
{
    EmbeddingMeasure measure;
    measure.kind = EmbeddingMeasureKind::LebesgueBox;
    measure.lower = std::move(lower);
    measure.upper = std::move(upper);
    return measure;
}

EmbeddingMeasure EmbeddingMeasure::uniformBox(Eigen::VectorXd lower,
                                              Eigen::VectorXd upper)
{
    EmbeddingMeasure measure;
    measure.kind = EmbeddingMeasureKind::UniformBox;
    measure.lower = std::move(lower);
    measure.upper = std::move(upper);
    return measure;
}

EmbeddingMeasure EmbeddingMeasure::gaussian(Eigen::VectorXd mean,
                                            Eigen::MatrixXd covariance)
{
    EmbeddingMeasure measure;
    measure.kind = EmbeddingMeasureKind::Gaussian;
    measure.mean = std::move(mean);
    measure.covariance = std::move(covariance);
    return measure;
}

int EmbeddingMeasure::dimension() const
{
    return static_cast<int>(isBox() ? lower.size() : mean.size());
}

bool EmbeddingMeasure::isBox() const
{
    return kind != EmbeddingMeasureKind::Gaussian;
}

double EmbeddingMeasure::mass() const
{
    switch (kind) {
        case EmbeddingMeasureKind::LebesgueBox: {
            long double volume = 1.0L;
            for (int d = 0; d < lower.size(); ++d) {
                volume *= static_cast<long double>(upper[d] - lower[d]);
            }
            return static_cast<double>(volume);
        }
        case EmbeddingMeasureKind::UniformBox:
        case EmbeddingMeasureKind::Gaussian:
            return 1.0;
    }
    return 1.0;
}

Eigen::VectorXd EmbeddingMeasure::firstMoment() const
{
    if (isBox()) {
        return mass() * 0.5 * (lower + upper);
    }
    return mean;
}

bool EmbeddingMeasure::covarianceIsDiagonal() const
{
    for (int i = 0; i < covariance.rows(); ++i) {
        for (int j = 0; j < covariance.cols(); ++j) {
            if (i != j && covariance(i, j) != 0.0) {
                return false;
            }
        }
    }
    return true;
}

KernelEmbedding::KernelEmbedding(KernelEmbeddingSpec spec)
    : spec_(std::move(spec))
{
    const int dimension = this->dimension();
    if (dimension < 1) {
        throw std::invalid_argument("kernel embedding needs lengthscales");
    }
    if (!(spec_.variance > 0.0) || !std::isfinite(spec_.variance)) {
        throw std::invalid_argument("signal variance must be positive");
    }
    for (int d = 0; d < dimension; ++d) {
        if (!(spec_.lengthscales[d] > 0.0) ||
            !std::isfinite(spec_.lengthscales[d])) {
            throw std::invalid_argument("length scales must be positive");
        }
    }
    const bool radial = spec_.kernel == EmbeddingKernel::Matern32Radial ||
                        spec_.kernel == EmbeddingKernel::Matern52Radial;
    if (radial && dimension >= 2) {
        const double nu =
            spec_.kernel == EmbeddingKernel::Matern32Radial ? 1.5 : 2.5;
        mixture_ = std::make_shared<const MaternMixtureRule>(
            maternMixtureRule(nu, spec_.mixture_abs_tol));
    }
}

void KernelEmbedding::validateMeasure(const EmbeddingMeasure& measure) const
{
    const int dimension = this->dimension();
    if (measure.dimension() != dimension) {
        throw std::invalid_argument("measure dimension differs from kernel");
    }
    if (measure.isBox()) {
        if (measure.upper.size() != dimension) {
            throw std::invalid_argument("box bounds differ in length");
        }
        for (int d = 0; d < dimension; ++d) {
            const double a = measure.lower[d];
            const double b = measure.upper[d];
            if (!std::isfinite(a) || !std::isfinite(b) || a > b) {
                throw std::invalid_argument("box bounds are invalid");
            }
            if (measure.kind == EmbeddingMeasureKind::UniformBox && !(a < b)) {
                throw std::invalid_argument(
                    "a uniform measure needs a box of positive width");
            }
        }
        return;
    }
    if (measure.covariance.rows() != dimension ||
        measure.covariance.cols() != dimension) {
        throw std::invalid_argument("Gaussian covariance has the wrong shape");
    }
    const double epsilon = std::numeric_limits<double>::epsilon();
    const double scale =
        std::max(1.0, measure.covariance.cwiseAbs().maxCoeff());
    if ((measure.covariance - measure.covariance.transpose())
            .cwiseAbs()
            .maxCoeff() > 8.0 * epsilon * scale) {
        throw std::invalid_argument("Gaussian covariance is not symmetric");
    }
    for (int d = 0; d < dimension; ++d) {
        if (!(measure.covariance(d, d) >= 0.0) ||
            !std::isfinite(measure.covariance(d, d)) ||
            !std::isfinite(measure.mean[d])) {
            throw std::invalid_argument("Gaussian measure is invalid");
        }
    }
    const bool product_kernel =
        spec_.kernel == EmbeddingKernel::Matern32Product ||
        spec_.kernel == EmbeddingKernel::Matern52Product || (dimension == 1);
    if (product_kernel && !measure.covarianceIsDiagonal()) {
        throw std::invalid_argument(
            "a product Matern kernel is not rotation invariant, so its kernel "
            "mean factors only against a Gaussian with diagonal covariance");
    }
    if (!measure.covarianceIsDiagonal()) {
        Eigen::LLT<Eigen::MatrixXd> llt(measure.covariance);
        if (llt.info() != Eigen::Success) {
            throw std::invalid_argument(
                "a Gaussian with full covariance must be positive definite");
        }
    }
}

double KernelEmbedding::kernel(const Eigen::Ref<const Eigen::VectorXd>& x,
                               const Eigen::Ref<const Eigen::VectorXd>& y) const
{
    const int dimension = this->dimension();
    if (usesMixture()) {
        double squared = 0.0;
        for (int d = 0; d < dimension; ++d) {
            const double u = (x[d] - y[d]) / spec_.lengthscales[d];
            squared += u * u;
        }
        return spec_.variance *
               maternMixtureProfile(*mixture_, std::sqrt(squared));
    }
    const Factor factor = factorOf(spec_.kernel, dimension);
    long double value = spec_.variance;
    for (int d = 0; d < dimension; ++d) {
        value *= factorJet(factor, spec_.lengthscales[d], x[d] - y[d]).v;
    }
    return static_cast<double>(value);
}

KernelJet KernelEmbedding::kernelJet(const Eigen::Ref<const Eigen::VectorXd>& x,
                                     const Eigen::Ref<const Eigen::VectorXd>& y,
                                     bool with_gradient,
                                     bool with_cross_hessian) const
{
    const int dimension = this->dimension();
    KernelJet jet;
    if (with_gradient) {
        jet.gradient_x = Eigen::VectorXd::Zero(dimension);
    }
    if (with_cross_hessian) {
        jet.cross_hessian = Eigen::MatrixXd::Zero(dimension, dimension);
    }
    if (usesMixture()) {
        const MaternMixtureRule& rule = *mixture_;
        Eigen::VectorXd difference(dimension);
        for (int d = 0; d < dimension; ++d) {
            difference[d] = x[d] - y[d];
        }
        double value = 0.0;
        for (int j = rule.nodeCount() - 1; j >= 0; --j) {
            const double scale = rule.variance_multipliers[j] / rule.nu;
            Eigen::VectorXd inverse_metric(dimension);
            double exponent = 0.0;
            for (int d = 0; d < dimension; ++d) {
                const double ell2 =
                    spec_.lengthscales[d] * spec_.lengthscales[d] * scale;
                inverse_metric[d] = 1.0 / ell2;
                exponent += difference[d] * difference[d] * inverse_metric[d];
            }
            const double node =
                spec_.variance * rule.weights[j] * std::exp(-0.5 * exponent);
            value += node;
            const Eigen::VectorXd scaled =
                inverse_metric.cwiseProduct(difference);
            if (with_gradient) {
                jet.gradient_x -= node * scaled;
            }
            if (with_cross_hessian) {
                Eigen::MatrixXd block = -scaled * scaled.transpose();
                block.diagonal() += inverse_metric;
                jet.cross_hessian += node * block;
            }
        }
        jet.value = value;
        return jet;
    }
    const Factor factor = factorOf(spec_.kernel, dimension);
    std::vector<Jet1> axes(dimension);
    std::vector<double> values(dimension);
    for (int d = 0; d < dimension; ++d) {
        axes[d] = factorJet(factor, spec_.lengthscales[d], x[d] - y[d]);
        values[d] = axes[d].v;
    }
    long double value = spec_.variance;
    for (int d = 0; d < dimension; ++d) {
        value *= static_cast<long double>(values[d]);
    }
    jet.value = static_cast<double>(value);
    if (with_gradient) {
        for (int a = 0; a < dimension; ++a) {
            jet.gradient_x[a] = static_cast<double>(
                spec_.variance * static_cast<long double>(axes[a].d1) *
                productExcept(values, a));
        }
    }
    if (with_cross_hessian) {
        for (int a = 0; a < dimension; ++a) {
            for (int b = 0; b < dimension; ++b) {
                long double entry = spec_.variance;
                if (a == b) {
                    entry *= -static_cast<long double>(axes[a].d2);
                    entry *= productExcept(values, a);
                } else {
                    entry *= -static_cast<long double>(axes[a].d1);
                    entry *= static_cast<long double>(axes[b].d1);
                    for (int c = 0; c < dimension; ++c) {
                        if (c != a && c != b) {
                            entry *= static_cast<long double>(values[c]);
                        }
                    }
                }
                jet.cross_hessian(a, b) = static_cast<double>(entry);
            }
        }
    }
    return jet;
}

MeanJet KernelEmbedding::kernelMean(const EmbeddingMeasure& measure,
                                    const Eigen::Ref<const Eigen::VectorXd>& x,
                                    bool with_gradient) const
{
    validateMeasure(measure);
    const int dimension = this->dimension();
    MeanJet result;
    const bool full_gaussian =
        !measure.isBox() && !measure.covarianceIsDiagonal();
    if (usesMixture()) {
        const MaternMixtureRule& rule = *mixture_;
        double value = 0.0;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(dimension);
        for (int j = rule.nodeCount() - 1; j >= 0; --j) {
            const double scale = rule.variance_multipliers[j] / rule.nu;
            Eigen::VectorXd ell(dimension);
            for (int d = 0; d < dimension; ++d) {
                ell[d] = spec_.lengthscales[d] * std::sqrt(scale);
            }
            ProductMean node;
            if (full_gaussian) {
                node = seGaussianFull(rule.weights[j] * spec_.variance,
                                      ell.cwiseProduct(ell), measure, x,
                                      with_gradient);
            } else {
                node = productMean(Factor::SE, rule.weights[j] * spec_.variance,
                                   ell, measure, x, with_gradient);
            }
            value += node.value;
            if (with_gradient) {
                gradient += node.gradient;
            }
        }
        result.value = value;
        result.gradient = gradient;
        return result;
    }
    const Factor factor = factorOf(spec_.kernel, dimension);
    ProductMean mean;
    if (full_gaussian) {
        mean = seGaussianFull(
            spec_.variance, spec_.lengthscales.cwiseProduct(spec_.lengthscales),
            measure, x, with_gradient);
    } else {
        mean = productMean(factor, spec_.variance, spec_.lengthscales, measure,
                           x, with_gradient);
    }
    result.value = mean.value;
    result.gradient = mean.gradient;
    return result;
}

double KernelEmbedding::doubleIntegral(const EmbeddingMeasure& measure) const
{
    validateMeasure(measure);
    const int dimension = this->dimension();
    const bool full_gaussian =
        !measure.isBox() && !measure.covarianceIsDiagonal();
    if (usesMixture()) {
        const MaternMixtureRule& rule = *mixture_;
        double value = 0.0;
        for (int j = rule.nodeCount() - 1; j >= 0; --j) {
            const double scale = rule.variance_multipliers[j] / rule.nu;
            Eigen::VectorXd ell(dimension);
            for (int d = 0; d < dimension; ++d) {
                ell[d] = spec_.lengthscales[d] * std::sqrt(scale);
            }
            value +=
                full_gaussian
                    ? seGaussianFullDouble(rule.weights[j] * spec_.variance,
                                           ell.cwiseProduct(ell), measure)
                    : productDouble(Factor::SE,
                                    rule.weights[j] * spec_.variance, ell,
                                    measure);
        }
        return value;
    }
    if (full_gaussian) {
        return seGaussianFullDouble(
            spec_.variance, spec_.lengthscales.cwiseProduct(spec_.lengthscales),
            measure);
    }
    return productDouble(factorOf(spec_.kernel, dimension), spec_.variance,
                         spec_.lengthscales, measure);
}

double KernelEmbedding::crossIntegral(const EmbeddingMeasure& a,
                                      const EmbeddingMeasure& b) const
{
    validateMeasure(a);
    validateMeasure(b);
    const int dimension = this->dimension();
    if (!a.isBox() || !b.isBox()) {
        const bool same = !a.isBox() && !b.isBox() && a.mean == b.mean &&
                          a.covariance == b.covariance;
        if (!same) {
            throw std::invalid_argument(
                "cross integrals are implemented for two boxes or for one "
                "Gaussian measure with itself");
        }
        return doubleIntegral(a);
    }
    const auto axisCross = [&](Factor factor, double ell, int d) {
        double value = boxCross(factor, ell, a.lower[d], a.upper[d], b.lower[d],
                                b.upper[d]);
        if (a.kind == EmbeddingMeasureKind::UniformBox) {
            value /= a.upper[d] - a.lower[d];
        }
        if (b.kind == EmbeddingMeasureKind::UniformBox) {
            value /= b.upper[d] - b.lower[d];
        }
        return value;
    };
    if (usesMixture()) {
        const MaternMixtureRule& rule = *mixture_;
        double value = 0.0;
        for (int j = rule.nodeCount() - 1; j >= 0; --j) {
            const double scale =
                std::sqrt(rule.variance_multipliers[j] / rule.nu);
            long double node = rule.weights[j] * spec_.variance;
            for (int d = 0; d < dimension; ++d) {
                node *= axisCross(Factor::SE, spec_.lengthscales[d] * scale, d);
            }
            value += static_cast<double>(node);
        }
        return value;
    }
    const Factor factor = factorOf(spec_.kernel, dimension);
    long double value = spec_.variance;
    for (int d = 0; d < dimension; ++d) {
        value *= axisCross(factor, spec_.lengthscales[d], d);
    }
    return static_cast<double>(value);
}

}  // namespace gpr::bo
