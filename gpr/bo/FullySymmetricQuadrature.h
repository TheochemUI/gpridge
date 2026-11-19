// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_BO_FULLY_SYMMETRIC_QUADRATURE_H_
#define GPR_BO_FULLY_SYMMETRIC_QUADRATURE_H_

#include <Eigen/Dense>
#include <vector>

#include "gpr/bo/KernelEmbedding.h"

namespace gpr::bo {

/// Symmetry group acting on the nodes.
enum class NodeSymmetry {
    /// All permutations of the coordinates and all sign changes
    /// (hyperoctahedral group). Needs equal lengthscales and equal box
    /// half-widths or equal Gaussian variances.
    FullySymmetric,
    /// Sign changes of each coordinate. Lengthscales and widths may differ.
    SignSymmetric,
};

struct FullySymmetricConfig {
    /// Largest number of nodes the object may enumerate; it guards memory.
    /// An orbit of a generator with n distinct non-zero entries in D
    /// dimensions has up to 2^D D! points.
    long long max_nodes = 4000000;
    /// Largest condition number of the compressed Gram matrix; zero selects
    /// (J eps)^(-2/3), as in BayesianQuadratureModel.
    double kappa_max = 0.0;
    /// Constant mean basis with a flat prior on its coefficient.
    bool constant_basis = false;
};

struct SymmetricIntegral {
    double mean = 0.0;
    double variance = 0.0;
    double prior_variance = 0.0;
    double explained_variance = 0.0;
    double basis_variance = 0.0;
    /// One weight per orbit; every node of an orbit has this weight.
    Eigen::VectorXd orbit_weights;
};

/// Bayesian quadrature on a union of orbits of a symmetry group, for a
/// kernel and a measure that are invariant under the group (Karvonen and
/// Saerkkae, 2018). The Gram matrix K commutes with the group action, so the
/// weights w = K^-1 z are constant on every orbit and the n x n solve
/// reduces to a J x J solve with the compressed matrix
///   N_jl = (1 / sqrt(|O_j| |O_l|)) sum_{x in O_j} sum_{y in O_l} k(x, y),
/// which costs sum_j |O_j| J kernel evaluations instead of n^2 and O(J^3)
/// for the factorisation.
class FullySymmetricQuadrature {
public:
    FullySymmetricQuadrature(KernelEmbedding embedding,
                             EmbeddingMeasure measure, NodeSymmetry symmetry,
                             const std::vector<Eigen::VectorXd>& generators,
                             FullySymmetricConfig config = {});

    [[nodiscard]] int dimension() const noexcept
    {
        return embedding_.dimension();
    }
    [[nodiscard]] Eigen::Index orbitCount() const noexcept
    {
        return static_cast<Eigen::Index>(orbit_sizes_.size());
    }
    [[nodiscard]] Eigen::Index nodeCount() const noexcept
    {
        return node_count_;
    }
    [[nodiscard]] const std::vector<long long>& orbitSizes() const noexcept
    {
        return orbit_sizes_;
    }
    /// Condition number of the compressed Gram matrix after the nugget.
    [[nodiscard]] double conditionNumber() const noexcept
    {
        return condition_;
    }
    [[nodiscard]] double nugget() const noexcept
    {
        return nugget_;
    }

    /// All nodes, orbit after orbit. The order is deterministic.
    [[nodiscard]] Eigen::MatrixXd nodes() const;
    /// First row index of each orbit in nodes(), plus a final total.
    [[nodiscard]] std::vector<Eigen::Index> orbitOffsets() const;

    /// Posterior of the integral from the orbit sums S_j = sum of f over
    /// orbit j.
    [[nodiscard]] SymmetricIntegral integrateOrbitSums(
        const Eigen::Ref<const Eigen::VectorXd>& orbit_sums) const;
    /// Same, from the values of f at nodes() in node order.
    [[nodiscard]] SymmetricIntegral integrate(
        const Eigen::Ref<const Eigen::VectorXd>& values) const;

    /// Weights on every node (the orbit weight repeated), the dense
    /// reference vector.
    [[nodiscard]] Eigen::VectorXd nodeWeights() const;

    /// Distinct points of the orbit of a generator.
    [[nodiscard]] static Eigen::MatrixXd orbit(
        const Eigen::Ref<const Eigen::VectorXd>& generator,
        NodeSymmetry symmetry);
    /// Number of distinct points of the orbit, from the closed form
    /// D! / prod(m_i!) * 2^(nonzero) for the full group.
    [[nodiscard]] static long long orbitSize(
        const Eigen::Ref<const Eigen::VectorXd>& generator,
        NodeSymmetry symmetry);

    /// All non-increasing index tuples (i_1 >= ... >= i_D >= 0) with
    /// sum i <= max_sum, mapped through positions[i]; positions[0] is
    /// normally 0. This is the generator set of a sparse-grid-like rule.
    [[nodiscard]] static std::vector<Eigen::VectorXd> generatorSet(
        int dimension, const Eigen::Ref<const Eigen::VectorXd>& positions,
        int max_sum);

private:
    void validate(NodeSymmetry symmetry) const;

    KernelEmbedding embedding_;
    EmbeddingMeasure measure_;
    NodeSymmetry symmetry_;
    FullySymmetricConfig config_;
    std::vector<Eigen::VectorXd> generators_;
    std::vector<long long> orbit_sizes_;
    Eigen::Index node_count_ = 0;
    Eigen::MatrixXd compressed_factor_;
    Eigen::VectorXd compressed_scale_;
    Eigen::VectorXd compressed_mean_;
    Eigen::VectorXd compressed_basis_;
    double prior_variance_ = 0.0;
    double nugget_ = 0.0;
    double condition_ = 1.0;
};

}  // namespace gpr::bo

#endif  // GPR_BO_FULLY_SYMMETRIC_QUADRATURE_H_
