// SPDX-License-Identifier: MIT
#include "GaussianTwistedRestriction.h"

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numbers>
#include <sstream>

namespace gpr::quantum::gaussian {
namespace {
double magnitude(const Matrix &matrix)
{
    return matrix.size() ? matrix.cwiseAbs().maxCoeff() : 0;
}
}  // namespace

double TwistedRestrictedResult::logPositiveDensity(double hbar) const
{
    if (!(hbar > 0) || !std::isfinite(hbar))
        throw std::invalid_argument("Expected finite positive hbar");
    if (!logAbsNormalizedDet || !std::isfinite(*logAbsNormalizedDet) ||
        inertia.negative || inertia.zero || unresolvedBorderEigenvalues ||
        inertia.positive != static_cast<std::size_t>(dimension))
        throw std::domain_error(
            "Restricted twisted Gaussian is not resolved and positive");
    const double logTwoPiHbar = std::log(2 * std::numbers::pi) + std::log(hbar);
    const double logDensity =
        -.5 * *logAbsNormalizedDet - .5 * codimension * logTwoPiHbar;
    if (!std::isfinite(logTwoPiHbar) || !std::isfinite(logDensity))
        throw std::overflow_error("Restricted twisted density is not finite");
    return logDensity;
}

TwistedRestrictedResult restrictedTraceDeterminant(
    const std::vector<Segment> &segments, const Matrix &twist,
    const Vector &unitNormal)
{
    return restrictedTraceDeterminant(segments, twist, Matrix(unitNormal));
}

TwistedRestrictedResult restrictedTraceDeterminant(
    const std::vector<Segment> &segments, const Matrix &twist,
    const Matrix &orthonormalNormals)
{
    if (segments.empty())
        throw std::invalid_argument(
            "Twisted restriction requires at least one segment");
    const Factorization open(segments);
    const Eigen::Index d = open.blockDimension();
    if (d < 1)
        throw std::invalid_argument(
            "Twisted restriction block dimension must be positive");
    constexpr double eps = std::numeric_limits<double>::epsilon();
    if (segments.size() >
        static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max() / d))
        throw std::overflow_error(
            "Twisted restriction dimension exceeds index range");
    const Eigen::Index total = static_cast<Eigen::Index>(segments.size()) * d;
    const Eigen::Index k = orthonormalNormals.cols();
    if (orthonormalNormals.rows() != total || k < 1 || k > total ||
        !orthonormalNormals.allFinite() ||
        (orthonormalNormals.transpose() * orthonormalNormals -
         Matrix::Identity(k, k))
                .norm() > 1e-10)
        throw std::invalid_argument(
            "Expected orthonormal constraints in the full cyclic nodal "
            "measure");
    if (twist.rows() != d || twist.cols() != d || !twist.allFinite())
        throw std::invalid_argument(
            "Twist must match the physical block dimension");
    const Matrix gram = twist.transpose() * twist;
    if (!gram.allFinite() || magnitude(gram - Matrix::Identity(d, d)) >
                                 64 * eps * d * std::max(1.0, magnitude(gram)))
        throw std::invalid_argument("Twist must be mass-metric orthogonal");
    Matrix endpoint = Matrix::Zero(d + k, d + k);
    endpoint.topLeftCorner(d, d) =
        segments.front().A +
        twist.transpose() * segments.back().rightEndpoint() * twist;
    endpoint.topRightCorner(d, k) = orthonormalNormals.topRows(d);
    endpoint.bottomLeftCorner(k, d) = orthonormalNormals.topRows(d).transpose();
    Matrix correction = Matrix::Zero(d + k, d + k);
    if (segments.size() == 1) {
        correction.topLeftCorner(d, d) =
            segments.front().L * twist +
            twist.transpose() * segments.front().L.transpose();
    } else {
        Matrix coupling = Matrix::Zero(open.interiorDimension(), d + k);
        coupling.topLeftCorner(d, d) -= segments.front().L.transpose();
        coupling.bottomLeftCorner(d, d) -= segments.back().L * twist;
        coupling.rightCols(k) =
            orthonormalNormals.bottomRows(open.interiorDimension());
        Matrix response(coupling.rows(), d + k);
        for (Eigen::Index col = 0; col < d + k; ++col)
            response.col(col) = open.solve(Vector(coupling.col(col)));
        correction = coupling.transpose() * response;
    }
    Matrix schur = endpoint - correction;
    const double reductionDimension =
        static_cast<double>(open.interiorDimension() + d + k);
    const double tolerance = 64 * eps * reductionDimension *
                             (magnitude(endpoint) + magnitude(correction));
    const double asymmetry = magnitude(schur - schur.transpose());
    if (!schur.allFinite() || !std::isfinite(tolerance) ||
        asymmetry > tolerance) {
        std::ostringstream message;
        message << "Restricted twisted border exceeds arithmetic roundoff "
                   "(asymmetry="
                << std::scientific << std::setprecision(17) << asymmetry
                << ", tolerance=" << tolerance
                << ", reduction_dimension=" << reductionDimension << ')';
        throw std::runtime_error(message.str());
    }
    schur = (.5 * schur + .5 * schur.transpose()).eval();
    Eigen::SelfAdjointEigenSolver<Matrix> eig(schur);
    if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite())
        throw std::runtime_error(
            "Restricted twisted border eigendecomposition failed");
    TwistedRestrictedResult result;
    result.duration = open.duration();
    result.dimension = total - k;
    result.codimension = k;
    result.inertia = open.inertia();
    double logDet = open.logAbsD();
    for (double value: eig.eigenvalues()) {
        if (std::abs(value) <= tolerance) {
            ++result.inertia.zero;
            ++result.unresolvedBorderEigenvalues;
        } else {
            if (value > 0)
                ++result.inertia.positive;
            else
                ++result.inertia.negative;
            logDet += std::log(std::abs(value));
        }
    }
    // Each orthonormal constraint contributes one positive and one negative
    // direction to the border, independently of the restricted signed inertia.
    if (result.inertia.positive < static_cast<std::size_t>(k) ||
        result.inertia.negative < static_cast<std::size_t>(k))
        throw std::runtime_error(
            "Border inertia cannot resolve its constraint pair");
    result.inertia.positive -= k;
    result.inertia.negative -= k;
    if (!result.unresolvedBorderEigenvalues) {
        if (!std::isfinite(logDet))
            throw std::overflow_error(
                "Nonfinite restricted twisted determinant");
        result.logAbsNormalizedDet = logDet;
    }
    return result;
}

static RestrictedCovarianceProjection restrictedProjection(
    const std::vector<Segment> &segments, const Matrix &twist,
    const Matrix &orthonormalNormals, const Matrix &features, double hbar,
    bool positive, RestrictedKernelSolution *retained = nullptr)
{
    const auto qualification =
        restrictedTraceDeterminant(segments, twist, orthonormalNormals);
    if (positive)
        qualification.logPositiveDensity(hbar);
    else if (!qualification.logAbsNormalizedDet || qualification.inertia.zero ||
             qualification.unresolvedBorderEigenvalues ||
             !std::isfinite(*qualification.logAbsNormalizedDet))
        throw std::domain_error(
            "Restricted inverse requires a resolved nonsingular kernel");
    const Factorization open(segments);
    const Eigen::Index d = open.blockDimension(), k = orthonormalNormals.cols();
    const Eigen::Index total = qualification.dimension + k;
    if (features.rows() != total || !features.cols() || !features.allFinite())
        throw std::invalid_argument(
            "Invalid linear observables for the restricted Gaussian");
    Matrix endpoint = Matrix::Zero(d + k, d + k);
    endpoint.topLeftCorner(d, d) =
        segments.front().A +
        twist.transpose() * segments.back().rightEndpoint() * twist;
    endpoint.topRightCorner(d, k) = orthonormalNormals.topRows(d);
    endpoint.bottomLeftCorner(k, d) = orthonormalNormals.topRows(d).transpose();
    Matrix coupling = Matrix::Zero(open.interiorDimension(), d + k);
    Matrix response = Matrix::Zero(open.interiorDimension(), d + k);
    Matrix interiorFeatures =
        Matrix::Zero(open.interiorDimension(), features.cols());
    if (segments.size() == 1) {
        endpoint.topLeftCorner(d, d) -=
            segments.front().L * twist +
            twist.transpose() * segments.front().L.transpose();
    } else {
        coupling.topLeftCorner(d, d) -= segments.front().L.transpose();
        coupling.bottomLeftCorner(d, d) -= segments.back().L * twist;
        coupling.rightCols(k) =
            orthonormalNormals.bottomRows(open.interiorDimension());
        for (Eigen::Index col = 0; col < d + k; ++col)
            response.col(col) = open.solve(Vector(coupling.col(col)));
        for (Eigen::Index col = 0; col < features.cols(); ++col)
            interiorFeatures.col(col) = open.solve(
                Vector(features.col(col).tail(open.interiorDimension())));
        endpoint -= coupling.transpose() * response;
    }
    Matrix right = Matrix::Zero(d + k, features.cols());
    right.topRows(d) = features.topRows(d);
    right -= coupling.transpose() * interiorFeatures;
    Eigen::FullPivLU<Matrix> border(endpoint);
    if (!border.isInvertible())
        throw std::runtime_error("Restricted covariance border is unresolved");
    const Matrix solved = border.solve(right);
    Matrix physical(total, features.cols());
    physical.topRows(d) = solved.topRows(d);
    if (open.interiorDimension())
        physical.bottomRows(open.interiorDimension()) =
            interiorFeatures - response * solved;
    if (!physical.allFinite())
        throw std::runtime_error("Nonfinite restricted covariance response");
    Matrix equation = orthonormalNormals * solved.bottomRows(k) - features;
    for (std::size_t j = 0; j < segments.size(); ++j) {
        const Matrix left = physical.middleRows(j * d, d);
        const Matrix rightNode =
            j + 1 < segments.size()
                ? Matrix(physical.middleRows((j + 1) * d, d))
                : Matrix(twist * physical.topRows(d));
        equation.middleRows(j * d, d) +=
            segments[j].A * left - segments[j].L * rightNode;
        const Matrix endContribution = segments[j].rightEndpoint() * rightNode -
                                       segments[j].L.transpose() * left;
        if (j + 1 < segments.size())
            equation.middleRows((j + 1) * d, d) += endContribution;
        else
            equation.topRows(d) += twist.transpose() * endContribution;
    }
    RestrictedCovarianceProjection result;
    result.relativeEquationResidual =
        equation.norm() / std::max(1.0, features.norm());
    result.relativeConstraintResidual =
        (orthonormalNormals.transpose() * physical).norm() /
        std::max(1.0, physical.norm());
    if (!std::isfinite(result.relativeEquationResidual) ||
        !std::isfinite(result.relativeConstraintResidual) ||
        result.relativeEquationResidual > 1e-8 ||
        result.relativeConstraintResidual > 1e-10)
        throw std::runtime_error(
            "Restricted covariance fails its original equation residual "
            "checks");
    if (retained) {
        retained->values = physical;
        retained->multipliers = solved.bottomRows(k);
        retained->relativeEquationResidual = result.relativeEquationResidual;
        retained->relativeConstraintResidual =
            result.relativeConstraintResidual;
    }
    const Matrix raw = hbar * features.transpose() * physical;
    result.symmetryRoundoffTolerance =
        64 * std::numeric_limits<double>::epsilon() * total * hbar *
        features.norm() *
        (physical.norm() + solved.norm() + interiorFeatures.norm() +
         response.norm() * solved.norm());
    if (!raw.allFinite() || !std::isfinite(result.symmetryRoundoffTolerance) ||
        (raw - raw.transpose()).norm() > result.symmetryRoundoffTolerance)
        throw std::runtime_error(
            "Restricted covariance symmetry exceeds arithmetic roundoff");
    result.covariance = (.5 * raw + .5 * raw.transpose()).eval();
    return result;
}
RestrictedKernelSolution solveRestrictedTraceKernel(
    const std::vector<Segment> &segments, const Matrix &twist,
    const Matrix &orthonormalNormals, const Matrix &sources)
{
    RestrictedKernelSolution result;
    restrictedProjection(segments, twist, orthonormalNormals, sources, 1.,
                         false, &result);
    return result;
}

RestrictedInverseDiagonalBlocks restrictedTraceInverseDiagonalBlocks(
    const std::vector<Segment> &segments, const Matrix &orthonormalNormals,
    const Matrix &twist)
{
    const Factorization open(segments);
    const Eigen::Index d = open.blockDimension();
    if (d < 1 ||
        segments.size() > static_cast<std::size_t>(
                              std::numeric_limits<Eigen::Index>::max() / d))
        throw std::overflow_error(
            "Twisted inverse diagonal dimension exceeds index range");
    const Eigen::Index k = orthonormalNormals.cols();
    const Eigen::Index total = d * static_cast<Eigen::Index>(segments.size());
    if (segments.size() < 2 || orthonormalNormals.rows() != total || k < 1 ||
        k > total || !orthonormalNormals.allFinite() ||
        (orthonormalNormals.transpose() * orthonormalNormals -
         Matrix::Identity(k, k))
                .norm() > 1e-10 ||
        twist.rows() != d || twist.cols() != d || !twist.allFinite())
        throw std::invalid_argument(
            "Invalid cyclic inverse diagonal-block inputs");
    const Matrix gram = twist.transpose() * twist;
    if ((gram - Matrix::Identity(d, d)).norm() >
        64 * std::numeric_limits<double>::epsilon() * d *
            std::max(1.0, gram.norm()))
        throw std::invalid_argument("Twist must be mass-metric orthogonal");

    Matrix border = Matrix::Zero(d + k, d + k);
    border.topLeftCorner(d, d) =
        segments.front().A +
        twist.transpose() * segments.back().rightEndpoint() * twist;
    border.topRightCorner(d, k) = orthonormalNormals.topRows(d);
    border.bottomLeftCorner(k, d) = orthonormalNormals.topRows(d).transpose();
    Matrix coupling = Matrix::Zero(open.interiorDimension(), d + k);
    coupling.topLeftCorner(d, d) = -segments.front().L.transpose();
    coupling.bottomLeftCorner(d, d) = -segments.back().L * twist;
    coupling.rightCols(k) =
        orthonormalNormals.bottomRows(open.interiorDimension());
    const Matrix response = open.solve(coupling);
    border.noalias() -= coupling.transpose() * response;
    border = (.5 * border + .5 * border.transpose()).eval();
    Eigen::FullPivLU<Matrix> factor(border);
    if (!factor.isInvertible())
        throw std::runtime_error(
            "Restricted inverse diagonal border is unresolved");
    const Matrix borderInverse = factor.solve(Matrix::Identity(d + k, d + k));
    const auto openDiagonal = open.inverseDiagonalBlocks();

    RestrictedInverseDiagonalBlocks result;
    result.blocks.reserve(segments.size());
    result.blocks.push_back((.5 * borderInverse.topLeftCorner(d, d) +
                             .5 * borderInverse.topLeftCorner(d, d).transpose())
                                .eval());
    for (std::size_t j = 0; j < openDiagonal.size(); ++j) {
        const Matrix localResponse = response.middleRows(j * d, d);
        Matrix block = openDiagonal[j] + localResponse * borderInverse *
                                             localResponse.transpose();
        result.blocks.push_back((.5 * block + .5 * block.transpose()).eval());
    }

    for (const auto &block: result.blocks)
        if (!block.allFinite())
            throw std::runtime_error(
                "Restricted inverse diagonal blocks are nonfinite");
    return result;
}

RestrictedInverseProjection restrictedTraceInverseProjection(
    const std::vector<Segment> &segments, const Matrix &twist,
    const Matrix &orthonormalNormals, const Matrix &features)
{
    const auto value = restrictedProjection(segments, twist, orthonormalNormals,
                                            features, 1., false);
    return {value.covariance, value.relativeEquationResidual,
            value.relativeConstraintResidual, value.symmetryRoundoffTolerance};
}

RestrictedCovarianceProjection restrictedTraceCovarianceProjection(
    const std::vector<Segment> &segments, const Matrix &twist,
    const Matrix &orthonormalNormals, const Matrix &features, double hbar)
{
    return restrictedProjection(segments, twist, orthonormalNormals, features,
                                hbar, true);
}

CurvatureRateInfluence nodalCurvatureRateInfluence(const Matrix &green,
                                                   double duration,
                                                   const Matrix &measured)
{
    const auto d = green.rows(), r = measured.cols();
    if (d < 1 || green.cols() != d || measured.rows() != d || r > d ||
        !green.allFinite() || !measured.allFinite() || !(duration > 0) ||
        !std::isfinite(duration) ||
        (green - green.transpose()).norm() >
            1e-10 * std::max(1., green.norm()) ||
        (measured.transpose() * measured - Matrix::Identity(r, r)).norm() >
            1e-10)
        throw std::invalid_argument(
            "Symmetric finite inverse and orthonormal measured basis required");
    CurvatureRateInfluence result;
    result.logGaussianRateGradient =
        -duration * (green + green.transpose()) / 4;
    if (!result.logGaussianRateGradient.allFinite())
        throw std::runtime_error("Curvature-rate gradient is not finite");
    result.unmeasuredDimension = d - r;
    result.unmeasuredDirection = Vector::Zero(d);
    result.unmeasuredGradient = Matrix::Zero(d, d);
    if (r == d) return result;
    const Matrix p = Matrix::Identity(d, d) - measured * measured.transpose();
    result.unmeasuredGradient = p * result.logGaussianRateGradient * p;
    result.unmeasuredGradient = (.5 * result.unmeasuredGradient +
                                 .5 * result.unmeasuredGradient.transpose())
                                    .eval();
    const Eigen::SelfAdjointEigenSolver<Matrix> spectrum(
        result.unmeasuredGradient);
    if (spectrum.info() != Eigen::Success)
        throw std::runtime_error(
            "Unmeasured determinant response eigensystem failed");
    Eigen::Index selected;
    result.largestAbsoluteInfluence =
        spectrum.eigenvalues().cwiseAbs().maxCoeff(&selected);
    result.frobeniusInfluence = result.unmeasuredGradient.norm();
    if (result.largestAbsoluteInfluence > 0) {
        Vector direction = p * spectrum.eigenvectors().col(selected);
        if (!(direction.norm() > 0))
            throw std::runtime_error(
                "Unmeasured influence direction is unresolved");
        result.unmeasuredDirection = direction.normalized();
    }
    return result;
}

}  // namespace gpr::quantum::gaussian
