// SPDX-License-Identifier: MIT
#include "GaussianSegments.h"
#include "gpr_sbom_digest.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <string>

namespace gpr::quantum::gaussian {
namespace {
// Keep the generated build-SBOM digest in the shared library without adding
// an ABI symbol.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::used]]
#endif
const char gprSbomSha256[] = GPR_SBOM_SHA256;

constexpr double eps = std::numeric_limits<double>::epsilon();
double magnitude(const Matrix &matrix)
{
    return matrix.size() ? matrix.cwiseAbs().maxCoeff() : 0;
}
void requireSymmetric(const Matrix &matrix)
{
    if (!matrix.rows() || matrix.rows() != matrix.cols() || !matrix.allFinite())
        throw std::invalid_argument("Expected a finite nonempty square matrix");
    const double tolerance = 64 * eps * matrix.rows() * magnitude(matrix);
    if (magnitude(matrix - matrix.transpose()) > tolerance)
        throw std::invalid_argument(
            "Matrix asymmetry exceeds floating-point roundoff");
}
void requireHbar(double hbar)
{
    if (!(hbar > 0) || !std::isfinite(hbar))
        throw std::invalid_argument("Expected finite positive hbar");
}
}  // namespace

Segment exactSegment(const Matrix &hessian, double duration)
{
    requireSymmetric(hessian);
    if (!(duration > 0) || !std::isfinite(duration))
        throw std::invalid_argument(
            "Expected finite positive segment duration");
    Eigen::SelfAdjointEigenSolver<Matrix> eig(.5 * hessian +
                                              .5 * hessian.transpose());
    if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite())
        throw std::runtime_error("Segment Hessian eigendecomposition failed");
    Vector a(hessian.rows()), l(hessian.rows());
    Segment out;
    out.duration = duration;
    out.minimumCausticDistance = std::numeric_limits<double>::infinity();
    for (Eigen::Index i = 0; i < hessian.rows(); ++i) {
        const double lambda = eig.eigenvalues()[i];
        const double frequency = std::sqrt(std::abs(lambda));
        const double x = duration * frequency;
        if (!std::isfinite(x))
            throw std::overflow_error(
                "Unrepresentable segment frequency-duration product");
        double logL;
        if (lambda < 0) {
            const double distance = std::numbers::pi - x;
            out.minimumCausticDistance =
                std::min(out.minimumCausticDistance, distance);
            if (!(distance > 32 * eps * std::numbers::pi))
                throw std::domain_error(
                    "Segment reaches or cannot resolve its first Dirichlet "
                    "caustic");
        }
        if (x < 1e-3) {
            const double z = std::copysign(x * x, lambda);
            a[i] = (1 + z / 3 - z * z / 45 + 2 * z * z * z / 945) / duration;
            logL = -std::log(duration) - z / 6 + z * z / 180 - z * z * z / 2835;
            l[i] = std::exp(logL);
        } else if (lambda > 0) {
            const double denominator = -std::expm1(-2 * x);
            a[i] = frequency * (1 + std::exp(-2 * x)) / denominator;
            logL = std::log(2 * frequency) - x - std::log(denominator);
            l[i] = std::exp(logL);
        } else {
            a[i] = frequency * std::cos(x) / std::sin(x);
            logL = std::log(frequency) - std::log(std::sin(x));
            l[i] = std::exp(logL);
        }
        if (!std::isfinite(a[i]) || !std::isfinite(logL) ||
            !std::isfinite(l[i]))
            throw std::overflow_error("Nonfinite exact segment coefficient");
        out.logDetL += logL;
    }
    out.A =
        eig.eigenvectors() * a.asDiagonal() * eig.eigenvectors().transpose();
    out.L =
        eig.eigenvectors() * l.asDiagonal() * eig.eigenvectors().transpose();
    if (!out.A.allFinite() || !out.L.allFinite() || !std::isfinite(out.logDetL))
        throw std::overflow_error("Nonfinite exact segment matrix");
    return out;
}

SingularBlockPivot::SingularBlockPivot(std::size_t index,
                                       double roundoffTolerance)
    : std::runtime_error("Singular or unresolved unpivoted Schur block " +
                         std::to_string(index) +
                         "; this is not a global zero-mode classification"),
      block(index),
      tolerance(roundoffTolerance)
{
}

Matrix Factorization::Pivot::solve(const Matrix &rhs) const
{
    return eigenvectors * ((eigenvectors.transpose() * rhs).array().colwise() /
                           eigenvalues.array())
                              .matrix();
}

Factorization::Factorization(const std::vector<Segment> &segments)
{
    if (segments.empty())
        throw std::invalid_argument("At least one segment is required");
    segments_ = segments.size();
    dimension_ = segments.front().A.rows();
    for (const auto &segment: segments) {
        requireSymmetric(segment.A);
        requireSymmetric(segment.rightEndpoint());
        requireSymmetric(segment.L);
        if (segment.A.rows() != dimension_ ||
            segment.rightEndpoint().rows() != dimension_ ||
            segment.L.rows() != dimension_ || !std::isfinite(segment.logDetL) ||
            !(segment.duration > 0) || !std::isfinite(segment.duration))
            throw std::invalid_argument(
                "Inconsistent segment dimensions or normalization");
        logDetL_ += segment.logDetL;
        duration_ += segment.duration;
    }
    for (std::size_t i = 0; i + 1 < segments.size(); ++i) {
        Matrix pivot = segments[i].rightEndpoint() + segments[i + 1].A;
        double arithmeticScale = magnitude(segments[i].rightEndpoint()) +
                                 magnitude(segments[i + 1].A) +
                                 magnitude(segments[i].L) +
                                 magnitude(segments[i + 1].L);
        if (i) {
            const Matrix correction =
                segments[i].L.transpose() * pivots_.back().solve(segments[i].L);
            pivot -= correction;
            arithmeticScale += magnitude(correction);
        }
        if (!pivot.allFinite() || magnitude(pivot - pivot.transpose()) >
                                      64 * eps * dimension_ * arithmeticScale)
            throw std::runtime_error(
                "Computed Schur block asymmetry exceeds arithmetic roundoff");
        Eigen::SelfAdjointEigenSolver<Matrix> eig(.5 * pivot +
                                                  .5 * pivot.transpose());
        if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite())
            throw std::runtime_error("Schur pivot eigendecomposition failed");
        const double tolerance = 64 * eps * dimension_ * arithmeticScale;
        for (double value: eig.eigenvalues()) {
            if (std::abs(value) <= tolerance)
                throw SingularBlockPivot(i, tolerance);
            value < 0 ? ++inertia_.negative : ++inertia_.positive;
            logAbsDetK_ += std::log(std::abs(value));
        }
        pivots_.push_back({eig.eigenvectors(), eig.eigenvalues()});
        if (i + 2 < segments.size()) offDiagonal_.push_back(-segments[i + 1].L);
    }
    if (!std::isfinite(duration_) || !std::isfinite(logDetL_) ||
        !std::isfinite(logAbsDetK_) || !std::isfinite(logAbsD()))
        throw std::overflow_error("Nonfinite composed determinant");
}

Eigen::Index Factorization::interiorDimension() const
{
    return dimension_ * static_cast<Eigen::Index>(pivots_.size());
}

Vector Factorization::solve(const Vector &rhs) const
{
    if (rhs.size() != interiorDimension() || !rhs.allFinite())
        throw std::invalid_argument("Invalid nodal right-hand side");
    Vector result = rhs;
    for (std::size_t i = 1; i < pivots_.size(); ++i)
        result.segment(i * dimension_, dimension_) -=
            offDiagonal_[i - 1].transpose() *
            pivots_[i - 1].solve(
                result.segment((i - 1) * dimension_, dimension_));
    for (std::size_t k = pivots_.size(); k > 0; --k) {
        const std::size_t i = k - 1;
        Vector block = result.segment(i * dimension_, dimension_);
        if (i + 1 < pivots_.size())
            block -= offDiagonal_[i] *
                     result.segment((i + 1) * dimension_, dimension_);
        result.segment(i * dimension_, dimension_) = pivots_[i].solve(block);
    }
    if (!result.allFinite()) throw std::overflow_error("Nonfinite Schur solve");
    return result;
}

Matrix Factorization::solve(const Matrix &rhs) const
{
    if (rhs.rows() != interiorDimension() || !rhs.cols() || !rhs.allFinite())
        throw std::invalid_argument("Invalid block-nodal right-hand side");
    Matrix result = rhs;
    for (std::size_t i = 1; i < pivots_.size(); ++i)
        result.middleRows(i * dimension_, dimension_) -=
            offDiagonal_[i - 1].transpose() *
            pivots_[i - 1].solve(
                result.middleRows((i - 1) * dimension_, dimension_));
    for (std::size_t k = pivots_.size(); k > 0; --k) {
        const std::size_t i = k - 1;
        Matrix block = result.middleRows(i * dimension_, dimension_);
        if (i + 1 < pivots_.size())
            block -= offDiagonal_[i] *
                     result.middleRows((i + 1) * dimension_, dimension_);
        result.middleRows(i * dimension_, dimension_) = pivots_[i].solve(block);
    }
    if (!result.allFinite())
        throw std::overflow_error("Nonfinite block Schur solve");
    return result;
}

std::vector<Matrix> Factorization::inverseDiagonalBlocks() const
{
    if (pivots_.empty()) return {};
    const Matrix identity = Matrix::Identity(dimension_, dimension_);
    std::vector<Matrix> diagonal(pivots_.size());
    diagonal.back() = pivots_.back().solve(identity);
    for (std::size_t k = pivots_.size() - 1; k > 0; --k) {
        const std::size_t i = k - 1;
        const Matrix inversePivot = pivots_[i].solve(identity);
        const Matrix response = inversePivot * offDiagonal_[i];
        diagonal[i] =
            inversePivot + response * diagonal[i + 1] * response.transpose();
        diagonal[i] = (.5 * diagonal[i] + .5 * diagonal[i].transpose()).eval();
    }
    return diagonal;
}

RestrictedDeterminant Factorization::restrictUnitNormal(
    const Vector &normal) const
{
    if (!normal.size() || normal.size() != interiorDimension() ||
        !normal.allFinite() ||
        std::abs(normal.squaredNorm() - 1) > 128 * eps * normal.size())
        throw std::invalid_argument(
            "Restriction requires a Euclidean-unit nodal normal");
    const Vector inverseNormal = solve(normal);
    long double quadratic = 0, absoluteSum = 0;
    for (Eigen::Index i = 0; i < normal.size(); ++i) {
        const long double term =
            static_cast<long double>(normal[i]) * inverseNormal[i];
        quadratic += term;
        absoluteSum += std::abs(term);
    }
    if (std::abs(quadratic) <= 128 * eps * normal.size() * absoluteSum)
        throw std::runtime_error(
            "Restricted cofactor quadratic is singular or unresolved");
    RestrictedDeterminant out;
    out.inverseQuadratic = static_cast<double>(quadratic);
    if (!std::isfinite(out.inverseQuadratic))
        throw std::overflow_error("Nonfinite restriction quadratic");
    out.logAbsD =
        logAbsD() + static_cast<double>(std::log(std::abs(quadratic)));
    out.sign = determinantSign() * (quadratic < 0 ? -1 : 1);
    out.inertia = inertia_;
    if (quadratic > 0) {
        if (!out.inertia.positive)
            throw std::runtime_error(
                "Inconsistent positive restriction inertia");
        --out.inertia.positive;
    } else {
        if (!out.inertia.negative)
            throw std::runtime_error(
                "Inconsistent negative restriction inertia");
        --out.inertia.negative;
    }
    out.physicalDimension = dimension_;
    out.duration = duration_;
    out.segments = segments_;
    return out;
}

double Factorization::logFixedEndpointKernel(double hbar) const
{
    requireHbar(hbar);
    if (inertia_.negative || inertia_.zero)
        throw std::domain_error(
            "Indefinite fixed-end Gaussian requires a contour prescription");
    return -.5 * dimension_ *
               (std::log(2 * std::numbers::pi) + std::log(hbar)) -
           .5 * logAbsD();
}

double logRestrictedDensityRatio(const Factorization &reference,
                                 const RestrictedDeterminant &restricted,
                                 double action, double hbar)
{
    requireHbar(hbar);
    if (!std::isfinite(action) || !std::isfinite(restricted.logAbsD))
        throw std::invalid_argument(
            "Nonfinite action or restricted determinant");
    if (restricted.physicalDimension != reference.blockDimension() ||
        !(restricted.duration > 0) || !std::isfinite(restricted.duration) ||
        std::abs(restricted.duration - reference.duration()) >
            128 * eps * (restricted.segments + reference.segmentCount()) *
                std::max(restricted.duration, reference.duration()))
        throw std::invalid_argument(
            "Reference and restricted operators require identical physical "
            "dimension and duration");
    if (reference.inertia().negative || reference.inertia().zero ||
        restricted.inertia.negative || restricted.inertia.zero ||
        restricted.sign != 1)
        throw std::domain_error(
            "A real Gaussian density requires positive restricted/reference "
            "operators");
    const double result =
        .5 * (reference.logAbsD() - restricted.logAbsD) -
        .5 * (std::log(2 * std::numbers::pi) + std::log(hbar)) - action / hbar;
    if (!std::isfinite(result))
        throw std::overflow_error("Nonfinite restricted log density");
    return result;
}
}  // namespace gpr::quantum::gaussian
