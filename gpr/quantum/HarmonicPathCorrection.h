// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gpr::quantum {
struct HarmonicPointCurvature {
    std::size_t node{};
    Eigen::VectorXd direction;
    double strength{};
};
struct HarmonicPointInertia {
    Eigen::Index positive{}, negative{}, unresolved{};
};

// The reference is the exact periodic harmonic Green function. Point
// curvatures include their imaginary-time quadrature weights. Only the
// update and constraint matrix is factored; the harmonic bath stays implicit.
class HarmonicPathCorrection {
    using V = Eigen::VectorXd;
    using M = Eigen::MatrixXd;
    V omega_;
    M modes_, directions_, smallVectors_;
    V smallValues_, signs_;
    std::vector<double> times_;
    std::vector<std::size_t> nodes_;
    std::vector<M> normals_;
    double period_{}, logRatio_{};
    Eigen::Index dimension_{}, codimension_{};
    HarmonicPointInertia inertia_;
    std::vector<M> modalGreen_;
    static void require(bool condition, const char* message)
    {
        if (!condition) throw std::invalid_argument(message);
    }
    V green(double distance) const
    {
        distance = std::abs(distance);
        V result(omega_.size());
        for (Eigen::Index k = 0; k < omega_.size(); ++k) {
            const double w = omega_[k];
            result[k] = (.5 / w) *
                        (std::exp(-w * distance) +
                         std::exp(-w * (period_ - distance))) /
                        (-std::expm1(-w * period_));
        }
        return result;
    }
    V greenNodes(std::size_t first, std::size_t second) const
    {
        if (modalGreen_.empty()) return green(times_[first] - times_[second]);
        V result(omega_.size());
        for (Eigen::Index k = 0; k < omega_.size(); ++k)
            result[k] = modalGreen_[k](first, second);
        return result;
    }

public:
    // modes maps the positive normal modes into mass-weighted physical
    // coordinates; an empty matrix denotes the identity. Constraint columns
    // use the Euclidean nodal measure and must be jointly orthonormal.
    HarmonicPathCorrection(V frequencies, double period,
                           std::vector<double> times,
                           const std::vector<HarmonicPointCurvature>& updates,
                           const M& normal, M modes = {},
                           double unresolvedTolerance = 1e-12,
                           std::vector<M> modalGreen = {})
        : omega_(std::move(frequencies)),
          modes_(std::move(modes)),
          times_(std::move(times)),
          period_(period),
          modalGreen_(std::move(modalGreen))
    {
        const auto d = omega_.size(),
                   n = static_cast<Eigen::Index>(times_.size());
        require(
            d > 0 && n > 0 && omega_.allFinite() &&
                (omega_.array() > 0).all() && period_ > 0 &&
                std::isfinite(period_) && std::isfinite(unresolvedTolerance) &&
                unresolvedTolerance >= 0,
            "Positive finite harmonic frequencies and thermal period required");
        require(n <= std::numeric_limits<Eigen::Index>::max() / d,
                "Nodal dimension exceeds range");
        dimension_ = n * d;
        codimension_ = normal.cols();
        require(codimension_ <= dimension_ && normal.rows() == dimension_ &&
                    normal.allFinite(),
                "Matching finite nodal constraint columns required");
        if (codimension_)
            require((normal.transpose() * normal -
                     M::Identity(codimension_, codimension_))
                            .norm() <= 1e-10,
                    "Nodal constraints must be jointly orthonormal");
        require(!modes_.size() ||
                    (modes_.rows() == d && modes_.cols() == d &&
                     modes_.allFinite() &&
                     (modes_.transpose() * modes_ - M::Identity(d, d)).norm() <=
                         1e-10),
                "Orthonormal harmonic normal modes required");
        for (Eigen::Index j = 0; j < n; ++j)
            require(std::isfinite(times_[j]) && times_[j] >= 0 &&
                        times_[j] < period_ &&
                        (!j || times_[j] > times_[j - 1]),
                    "Distinct increasing imaginary times inside one period "
                    "required");
        require(green(0).allFinite(),
                "Harmonic reference response exceeds numerical range");
        require(modalGreen_.empty() ||
                    modalGreen_.size() == static_cast<std::size_t>(d),
                "One nodal reference Green matrix per harmonic mode required");
        for (auto& matrix: modalGreen_) {
            require(matrix.rows() == n && matrix.cols() == n &&
                        matrix.allFinite() &&
                        (matrix - matrix.transpose()).norm() <=
                            1e-12 * std::max(1., matrix.norm()),
                    "Matching finite symmetric modal Green matrices required");
            matrix = (.5 * matrix + .5 * matrix.transpose()).eval();
            const Eigen::LDLT<M> factor(matrix);
            require(factor.info() == Eigen::Success &&
                        (factor.vectorD().array() > 0).all(),
                    "Modal reference Green matrix must be positive");
        }
        std::vector<V> columns;
        std::vector<double> signs;
        Eigen::Index negativeSigns = 0;
        for (const auto& update: updates) {
            require(update.node < times_.size() &&
                        update.direction.size() == d &&
                        update.direction.allFinite() &&
                        std::isfinite(update.strength),
                    "Finite matching point curvature required");
            if (update.strength == 0) continue;
            require(update.direction.squaredNorm() > 0,
                    "A nonzero point curvature needs a resolved direction");
            V column = modes_.size() ? V(modes_.transpose() * update.direction)
                                     : update.direction;
            column *= std::sqrt(std::abs(update.strength));
            require(column.allFinite(),
                    "Point curvature exceeds the harmonic coordinate range");
            nodes_.push_back(update.node);
            columns.push_back(std::move(column));
            signs.push_back(update.strength < 0 ? -1. : 1.);
            negativeSigns += update.strength < 0;
        }
        const auto r = static_cast<Eigen::Index>(columns.size()),
                   size = r + codimension_;
        signs_ = Eigen::Map<const V>(signs.data(), r);
        directions_.resize(d, r);
        for (Eigen::Index j = 0; j < r; ++j)
            directions_.col(j) = columns[j];
        for (Eigen::Index j = 0; j < n; ++j) {
            // No constraint columns: the block is empty and the matrix has
            // no storage, so middleRows at a later node would offset null.
            M block = codimension_ == 0 ? M(d, 0) : normal.middleRows(j * d, d);
            if (modes_.size() && codimension_)
                block = (modes_.transpose() * block).eval();
            normals_.push_back(std::move(block));
        }
        M small = M::Zero(size, size);
        V rowScales = V::Ones(size);
        for (Eigen::Index i = 0; i < r; ++i) {
            for (Eigen::Index j = 0; j < r; ++j)
                small(i, j) =
                    (directions_.col(i).array() * directions_.col(j).array() *
                     greenNodes(nodes_[i], nodes_[j]).array())
                        .sum();
            rowScales[i] += small(i, i);
            small(i, i) += signs[i];
            for (Eigen::Index j = 0; j < n && codimension_; ++j)
                small.block(i, r, 1, codimension_).noalias() +=
                    (directions_.col(i).array() *
                     greenNodes(nodes_[i], j).array())
                        .matrix()
                        .transpose() *
                    normals_[j];
        }
        if (codimension_) {
            small.bottomLeftCorner(codimension_, r) =
                small.topRightCorner(r, codimension_).transpose();
            for (Eigen::Index i = 0; i < n; ++i)
                for (Eigen::Index j = 0; j < n; ++j)
                    small.bottomRightCorner(codimension_, codimension_)
                        .noalias() += normals_[i].transpose() *
                                      greenNodes(i, j).asDiagonal() *
                                      normals_[j];
        }
        require(small.allFinite(), "Reduced harmonic response is nonfinite");
        small = (.5 * small + .5 * small.transpose()).eval();
        for (Eigen::Index j = 0; j < codimension_; ++j)
            rowScales[r + j] = small(r + j, r + j);
        require(rowScales.allFinite() && (rowScales.array() > 0).all(),
                "Resolved positive reference Gram diagonals required");
        Eigen::Index negativeSmall = 0, zeroSmall = 0;
        if (size) {
            V scales = V::Ones(size);
            for (Eigen::Index j = 0; j < size; ++j) {
                // Unsigned Gram scales retain the arithmetic size of both
                // terms when a physical fluctuation eigenvalue cancels.
                scales[j] = 1 / std::sqrt(rowScales[j]);
                logRatio_ -= 2 * std::log(scales[j]);
            }
            small = (scales.asDiagonal() * small).eval();
            small = (small * scales.asDiagonal()).eval();
            Eigen::SelfAdjointEigenSolver<M> spectrum(small);
            if (spectrum.info() != Eigen::Success ||
                !spectrum.eigenvalues().allFinite())
                throw std::runtime_error(
                    "Reduced harmonic response eigensolve fails");
            smallVectors_ = scales.asDiagonal() * spectrum.eigenvectors();
            smallValues_ = spectrum.eigenvalues();
            const double scale =
                std::max(1., smallValues_.cwiseAbs().maxCoeff());
            for (double value: smallValues_) {
                if (std::abs(value) <= unresolvedTolerance * scale)
                    ++zeroSmall;
                else {
                    negativeSmall += value < 0;
                    logRatio_ += std::log(std::abs(value));
                }
            }
        } else {
            smallVectors_.resize(0, 0);
            smallValues_.resize(0);
        }
        // Haynsworth inertia for the signed update and the constraint border.
        inertia_.negative = negativeSigns - negativeSmall - zeroSmall;
        inertia_.unresolved = zeroSmall;
        inertia_.positive =
            dimension_ - codimension_ - inertia_.negative - zeroSmall;
        if (inertia_.negative < 0 || inertia_.positive < 0)
            throw std::runtime_error(
                "Reduced harmonic inertia exceeds the nodal subspace");
    }
    const HarmonicPointInertia& inertia() const
    {
        return inertia_;
    }
    Eigen::Index reducedDimension() const
    {
        return smallValues_.size();
    }
    Eigen::Index nodalDimension() const
    {
        return dimension_;
    }
    double logAbsDeterminantRatio() const
    {
        if (inertia_.unresolved)
            throw std::domain_error(
                "An unresolved fluctuation determinant has no logarithm");
        return logRatio_;
    }
    // A negative direction v defines a positive Gaussian section by
    // (K v)^T dq=0 inside the existing constraint plane. This is a specified
    // dividing section, rather than the Euclidean negative eigenvector.
    V stableSectionNormal() const
    {
        require(
            inertia_.negative == 1 && inertia_.unresolved == 0,
            "A Gaussian saddle section needs one resolved unstable direction");
        const auto d = omega_.size(),
                   n = static_cast<Eigen::Index>(times_.size());
        const auto r = directions_.cols(), k = codimension_;
        M gram = M::Zero(r, r), cross = M::Zero(r, k),
          constraint = M::Zero(k, k);
        for (Eigen::Index i = 0; i < r; ++i) {
            for (Eigen::Index j = 0; j < r; ++j)
                gram(i, j) =
                    (directions_.col(i).array() * directions_.col(j).array() *
                     greenNodes(nodes_[i], nodes_[j]).array())
                        .sum();
            for (Eigen::Index j = 0; j < n && k; ++j)
                cross.row(i).noalias() += (directions_.col(i).array() *
                                           greenNodes(nodes_[i], j).array())
                                              .matrix()
                                              .transpose() *
                                          normals_[j];
        }
        M projected = M::Zero(r, r);
        if (k) {
            for (Eigen::Index i = 0; i < n; ++i)
                for (Eigen::Index j = 0; j < n; ++j)
                    constraint.noalias() += normals_[i].transpose() *
                                            greenNodes(i, j).asDiagonal() *
                                            normals_[j];
            const Eigen::LDLT<M> factor(constraint);
            require(factor.info() == Eigen::Success &&
                        (factor.vectorD().array() > 0).all(),
                    "Saddle-section reference constraint Gram matrix must be "
                    "positive");
            projected = cross * factor.solve(cross.transpose());
        }
        M restricted = gram - projected;
        restricted = (.5 * restricted + .5 * restricted.transpose()).eval();
        const Eigen::SelfAdjointEigenSolver<M> eig(restricted);
        require(eig.info() == Eigen::Success,
                "Saddle-section reference Gram spectrum is unresolved");
        const double threshold = 64 * std::numeric_limits<double>::epsilon() *
                                 (gram.norm() + projected.norm());
        require(eig.eigenvalues().minCoeff() >= -threshold,
                "Saddle-section reference Gram matrix is indefinite");
        const auto count = (eig.eigenvalues().array() > threshold).count();
        require(count > 0, "Saddle section has no resolved update direction");
        const M basis = eig.eigenvectors().rightCols(count);
        const V roots = eig.eigenvalues().tail(count).array().sqrt();
        const M reduced = M::Identity(count, count) +
                          roots.asDiagonal() * basis.transpose() *
                              signs_.asDiagonal() * basis * roots.asDiagonal();
        const Eigen::SelfAdjointEigenSolver<M> unstable(reduced);
        require(unstable.info() == Eigen::Success &&
                    unstable.eigenvalues()[0] < 0 &&
                    (count == 1 || unstable.eigenvalues()[1] > 0),
                "Saddle section has no unique negative reference direction");
        const V coefficients =
            basis *
            (unstable.eigenvectors().col(0).array() / roots.array()).matrix();
        const V normalWeights =
            coefficients + signs_.asDiagonal() * (restricted * coefficients);
        V normal = V::Zero(dimension_);
        for (Eigen::Index j = 0; j < r; ++j)
            normal.segment(nodes_[j] * d, d) +=
                directions_.col(j) * normalWeights[j];
        V component = V::Zero(k);
        for (Eigen::Index j = 0; j < n && k; ++j)
            component += normals_[j].transpose() * normal.segment(j * d, d);
        for (Eigen::Index j = 0; j < n && k; ++j)
            normal.segment(j * d, d) -= normals_[j] * component;
        require(normal.allFinite() && normal.norm() > 0,
                "Saddle-section normal is unresolved");
        normal /= normal.norm();
        if (modes_.size())
            for (Eigen::Index j = 0; j < n; ++j)
                normal.segment(j * d, d) =
                    (modes_ * normal.segment(j * d, d)).eval();
        return normal;
    }
    // Response may be indefinite at a saddle. A probability covariance is
    // returned only after every unstable and unresolved direction is removed.
    M marginalResponse(std::size_t node) const
    {
        require(node < times_.size(),
                "Harmonic marginal node is outside the path");
        if (inertia_.unresolved)
            throw std::domain_error(
                "An unresolved fluctuation response has no inverse");
        const auto d = omega_.size(), r = directions_.cols();
        M cross = M::Zero(d, r + codimension_);
        for (Eigen::Index j = 0; j < r; ++j)
            cross.col(j) =
                greenNodes(node, nodes_[j]).cwiseProduct(directions_.col(j));
        for (std::size_t j = 0; j < times_.size() && codimension_; ++j)
            cross.rightCols(codimension_).noalias() +=
                greenNodes(node, j).asDiagonal() * normals_[j];
        M response = greenNodes(node, node).asDiagonal();
        if (smallValues_.size()) {
            const M projected = cross * smallVectors_;
            response.noalias() -= projected *
                                  smallValues_.cwiseInverse().asDiagonal() *
                                  projected.transpose();
        }
        if (modes_.size())
            response = (modes_ * response * modes_.transpose()).eval();
        response = M(.5 * response + .5 * response.transpose());
        if (!response.allFinite())
            throw std::runtime_error(
                "Harmonic marginal response is not finite");
        return response;
    }
    M marginalCovariance(std::size_t node, double hbar) const
    {
        require(hbar > 0 && std::isfinite(hbar),
                "Positive finite hbar required");
        if (inertia_.negative || inertia_.unresolved)
            throw std::domain_error(
                "A real Gaussian covariance requires a stable transverse "
                "subspace");
        const M covariance = hbar * marginalResponse(node);
        if (!covariance.allFinite())
            throw std::runtime_error(
                "Harmonic marginal covariance is not finite");
        return covariance;
    }
};
}  // namespace gpr::quantum
