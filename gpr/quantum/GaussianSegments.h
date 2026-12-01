// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace gpr::quantum::gaussian {
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;

// Physical mass-weighted Hessians have units of inverse imaginary time squared.
// exactSegment represents its complete Dirichlet bridge. Explicit endpoint
// blocks also describe a normalized link quadratic with supplied logDetL.
struct Segment {
    Matrix A;
    Matrix L;
    double logDetL{};
    double duration{};
    double minimumCausticDistance{};
    // An empty right block denotes the same endpoint curvature as A.
    Matrix rightA;
    const Matrix &rightEndpoint() const
    {
        return rightA.size() ? rightA : A;
    }
};

Segment exactSegment(const Matrix &hessian, double duration);

struct Inertia {
    std::size_t positive{};
    std::size_t negative{};
    std::size_t zero{};
};

class SingularBlockPivot : public std::runtime_error {
public:
    std::size_t block;
    double tolerance;
    SingularBlockPivot(std::size_t index, double roundoffTolerance);
};

struct RestrictedDeterminant {
    double logAbsD{};
    int sign{};
    Inertia inertia;
    double inverseQuadratic{};
    Eigen::Index physicalDimension{};
    double duration{};
    std::size_t segments{};
};

// An indefinite factorization retains signed determinants and inertia; its real
// Gaussian integral is not defined without a separate contour prescription.
class Factorization {
    struct Pivot {
        Matrix eigenvectors;
        Vector eigenvalues;
        Matrix solve(const Matrix &rhs) const;
    };
    std::vector<Pivot> pivots_;
    std::vector<Matrix> offDiagonal_;
    Eigen::Index dimension_{};
    double logDetL_{};
    double logAbsDetK_{};
    Inertia inertia_;
    double duration_{};
    std::size_t segments_{};

public:
    explicit Factorization(const std::vector<Segment> &segments);
    Eigen::Index blockDimension() const
    {
        return dimension_;
    }
    Eigen::Index interiorDimension() const;
    double duration() const
    {
        return duration_;
    }
    std::size_t segmentCount() const
    {
        return segments_;
    }
    double logAbsDetK() const
    {
        return logAbsDetK_;
    }
    double logAbsD() const
    {
        return logAbsDetK_ - logDetL_;
    }
    int determinantSign() const
    {
        return inertia_.negative % 2 ? -1 : 1;
    }
    const Inertia &inertia() const
    {
        return inertia_;
    }
    Vector solve(const Vector &rhs) const;
    Matrix solve(const Matrix &rhs) const;
    std::vector<Matrix> inverseDiagonalBlocks() const;
    // The caller supplies a Euclidean-unit vector in the full nodal measure.
    // A singular Schur pivot is a representation failure, not a phase decision.
    RestrictedDeterminant restrictUnitNormal(const Vector &normal) const;
    double logFixedEndpointKernel(double hbar) const;
};

// Ratio of a restricted fixed-end Gaussian density to an unrestricted
// reference. This supplies neither a collective-coordinate range nor a physical
// splitting.
double logRestrictedDensityRatio(const Factorization &reference,
                                 const RestrictedDeterminant &restricted,
                                 double action, double hbar);
}  // namespace gpr::quantum::gaussian
