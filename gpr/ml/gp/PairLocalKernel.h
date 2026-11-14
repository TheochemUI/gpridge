// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#ifndef GPR_ML_GP_PAIRLOCALKERNEL_H_
#define GPR_ML_GP_PAIRLOCALKERNEL_H_

#include <Eigen/Dense>
#include <optional>
#include <vector>

#include "../../../structures/Structures.h"

namespace gpr {
namespace pairlocal {

/// The Sexpat kernel on radial pair features,
///
///   K_ij = m exp(-S_ij),   S_ij = sum_f w_f (q_if - q_jf)^2,   w_f = 1 /
///   l_t(f)^2,
///
/// has a joint [energy; gradient] covariance whose (i, j) tile over the
/// channels (E, x_1, ..., x_D) is
///
///   K_ij [ 1      h_j^T            ]
///        [ -g_i   -g_i h_j^T + 2 S ],   g_i = 2 sum_f w_f d_f J_if,
///                                      h_j = 2 sum_f w_f d_f J_jf,
///                                      S   = sum_f w_f J_if J_jf^T,
///
/// with d_f = q_if - q_jf and J_if the Cartesian gradient of pair f at
/// configuration i. J_if has six non-zero entries (the two atoms of the
/// pair), so S and the length-scale derivatives of the tile are sums of
/// 3 x 3 products over pairs: the tile costs O(D^2 + 36 F) instead of a
/// walk over every channel pair. The training covariance and its
/// hyperparameter contractions are assembled tile by tile here.

struct Pair {
    Eigen::Index first = -1;   ///< moving atom whose gradient is stored
    Eigen::Index second = -1;  ///< moving partner (gradient negated) or -1
    Eigen::Index type = -1;    ///< pair type (length-scale index)
};

/// Radial features of every active pair per configuration and the gradient
/// of each with respect to its first atom. Compact features are zero beyond
/// their cutoff; the fixed pair ordering also covers cross covariances.
struct Geometry {
    Eigen::Index n_conf = 0;
    Eigen::Index dof = 0;  ///< 3 x moving atoms
    Eigen::Index n_pt = 0;
    std::vector<Pair> pairs;
    Eigen::MatrixXd q;     ///< n_conf x F
    Eigen::MatrixXd grad;  ///< n_conf x 3F
    bool valid = false;
};

/// Builds the geometry from the moving-atom coordinates of every
/// configuration (one row each; extra columns are ignored). Pairs are
/// enumerated as Distance::dist_at does. A finite cutoff uses the same
/// switched inverse distance and gradient as PairCutoff. Geometry is shared
/// across all Cartesian channel pairs and hyperparameter evaluations.
[[nodiscard]] bool buildGeometry(const AtomsConfiguration& configuration,
                                 const Eigen::MatrixXd& positions,
                                 Geometry& geometry);
[[nodiscard]] bool buildGeometry(const AtomsConfiguration& configuration,
                                 const Eigen::MatrixXd& positions,
                                 Geometry& geometry, double far_radius);

/// Amplitude and one inverse squared length per pair type from the packed
/// log parameters [log m, log l_1, ..., log l_P] (a single log length is
/// shared by every type). An infinite log length gives weight zero.
struct Weights {
    double magnitude = 0.0;
    Eigen::VectorXd inverse_square;  ///< per pair type
    bool scalar_length = false;
    bool valid = false;
};
[[nodiscard]] Weights weightsFromLogParameters(const Eigen::VectorXd& theta,
                                               Eigen::Index n_pt);

/// One configuration pair of the joint covariance and its derivatives with
/// respect to log m (parameter 0) and each log length (parameters 1..P,
/// or the single parameter 1 for a shared length).
class TileEvaluator {
public:
    TileEvaluator(const Geometry& geometry, const Weights& weights);
    /// Cross tiles between the configurations of two geometries of the
    /// same atoms: i indexes `left`, j indexes `right`.
    TileEvaluator(const Geometry& left, const Geometry& right,
                  const Weights& weights);
    /// Compact derivative groups, indexed by fine pair type. Each group
    /// parameter moves all of its members' log lengths together. Group IDs
    /// must cover 0..G-1; an empty map retains the fine-coordinate workspace.
    TileEvaluator(const Geometry& geometry, const Weights& weights,
                  const std::vector<Eigen::Index>& derivative_groups);
    TileEvaluator(const Geometry& left, const Geometry& right,
                  const Weights& weights,
                  const std::vector<Eigen::Index>& derivative_groups);

    [[nodiscard]] Eigen::Index tileSize() const noexcept
    {
        return geometry_.dof + 1;
    }
    /// 1 + number of log lengths.
    [[nodiscard]] Eigen::Index parameterCount() const noexcept
    {
        return 1 + length_count_;
    }

    void prepare(Eigen::Index i, Eigen::Index j);

    /// The dense tile of parameter `parameter` (0 is the covariance itself,
    /// which equals its derivative with respect to log m).
    void tile(Eigen::Index parameter, Eigen::MatrixXd& out) const;

    /// Exact first and second derivatives along one packed log-parameter
    /// direction. Pair products use their six-entry Cartesian support.
    void directional(const Eigen::VectorXd& direction, Eigen::MatrixXd& first,
                     Eigen::MatrixXd& second) const;

    /// Frobenius products of a weight tile with the covariance tile and
    /// every derivative tile: out(p) = <W, dK/dtheta_p>, out(0) = <W, K>.
    /// Entry (c, c') of W sits at W[c * row_stride + c' * col_stride]. When
    /// `lower_only` the tile is the diagonal tile i == j and only the entries
    /// with c >= c' are read.
    void contract(const double* W, Eigen::Index row_stride,
                  Eigen::Index col_stride, bool lower_only,
                  Eigen::VectorXd& out) const;

    /// alpha_i^T (dK/dtheta_p) alpha_j for every parameter, with the tiles
    /// of the two weight vectors given channel-contiguous.
    void quadratic(const double* alpha_i, const double* alpha_j,
                   Eigen::VectorXd& out) const;

    /// Apply every derivative tile to one channel vector without materializing
    /// the tiles. out(p, c) is the c-th component of (dK/dtheta_p) vector;
    /// transpose=true applies each transposed tile. Workspace is O(G D).
    void action(const double* vector, bool transpose,
                Eigen::MatrixXd& out) const;

    /// Diagonal of every parameter tile: out(p, c). Meaningful for i == j,
    /// where the kernel nugget scales the diagonal.
    void diagonals(Eigen::MatrixXd& out) const;

    /// Rank-k factor U S U^T added to the pair quadratic form. Empty or a
    /// zero S leaves every tile on the ARD kernel. The factor is cached as
    /// Z = q U and P = U^T J, so each tile is a rank-k update.
    void adoptMetric(const Eigen::MatrixXd* U, const Eigen::MatrixXd* S);

    /// Euclidean gradient of weight : tile with respect to U and S.
    /// `weight` is the (1+D) tile of 1/2 (alpha alpha^T - K^{-1}).
    void accumulateMetricDerivative(const Eigen::MatrixXd& weight,
                                    Eigen::MatrixXd& gU,
                                    Eigen::MatrixXd& gS) const;

private:
    const Geometry& geometry_;  ///< the left (row) configurations
    const Geometry& right_;     ///< the right (column) configurations
    const Weights& weights_;
    Eigen::Index length_count_ = 0;
    std::vector<Eigen::Index> derivative_groups_;
    Eigen::Index i_ = -1;
    Eigen::Index j_ = -1;
    double kernel_ = 0.0;
    Eigen::VectorXd s_t_;      ///< per derivative group: sum w_f d_f^2
    Eigen::VectorXd coef_;     ///< per pair: 2 w_f d_f
    Eigen::VectorXd g_, h_;    ///< dof
    Eigen::MatrixXd gt_, ht_;  ///< derivative groups x dof
    bool metric_ = false;
    double factor_ = 1.0;
    double extra_ = 0.0;
    Eigen::MatrixXd metric_A_;
    Eigen::MatrixXd metric_Z_left_;
    Eigen::MatrixXd metric_Z_right_;
    std::vector<Eigen::MatrixXd> metric_P_left_;
    std::vector<Eigen::MatrixXd> metric_P_right_;
    Eigen::VectorXd g_low_, h_low_;
    Eigen::MatrixXd low_hess_;
    void metricCorrection(Eigen::MatrixXd& correction) const;
    void applyMetric(Eigen::MatrixXd& ard, bool covariance,
                     double length_term) const;
    [[nodiscard]] Eigen::Index groupIndex(Eigen::Index type) const noexcept
    {
        return derivative_groups_.empty()
                   ? type
                   : derivative_groups_[static_cast<std::size_t>(type)];
    }
    [[nodiscard]] Eigen::Index lengthIndex(Eigen::Index type) const noexcept
    {
        return weights_.scalar_length ? 0 : type;
    }
};

/// Covariance tiles between the observations of one or two tiled training
/// layouts (every observation's energy and gradient channels contiguous,
/// in the order the layout's tile index lists them).
class TiledLayoutSource {
public:
    /// Prepares the tiles among the observations of `x_tiled`; false when
    /// the tiles do not cover the configuration or the parameters.
    bool prepare(const AtomsConfiguration& configuration,
                 const Eigen::VectorXd& theta, const Eigen::MatrixXd& x_tiled,
                 Eigen::Index tile_size, const Eigen::VectorXd& tile_ind);
    /// Prepares the cross tiles between the observations of `left` (rows)
    /// and `right` (columns).
    bool prepare(const AtomsConfiguration& configuration,
                 const Eigen::VectorXd& theta, const Eigen::MatrixXd& left,
                 Eigen::Index left_tile, const Eigen::VectorXd& left_ind,
                 const Eigen::MatrixXd& right, Eigen::Index right_tile,
                 const Eigen::VectorXd& right_ind);
    bool prepare(const AtomsConfiguration& configuration,
                 const Eigen::VectorXd& theta, const Eigen::MatrixXd& left,
                 Eigen::Index left_tile, const Eigen::VectorXd& left_ind,
                 const Eigen::MatrixXd& right, Eigen::Index right_tile,
                 const Eigen::VectorXd& right_ind, double far_radius);
    [[nodiscard]] bool ready() const noexcept
    {
        return evaluator_.has_value();
    }
    /// The covariance tile between left observation i and right
    /// observation j in the layouts' channel orders.
    void tile(Eigen::Index i, Eigen::Index j, Eigen::MatrixXd& out);

private:
    [[nodiscard]] static bool channelOrder(const Eigen::VectorXd& tile_ind,
                                           Eigen::Index tile_size,
                                           std::vector<Eigen::Index>& order);
    [[nodiscard]] static bool positionsOf(const Eigen::MatrixXd& x_tiled,
                                          Eigen::Index tile_size,
                                          Eigen::Index dof,
                                          Eigen::MatrixXd& positions);
    Geometry left_;
    Geometry right_;
    Weights weights_;
    std::optional<TileEvaluator> evaluator_;
public:
    /// The same factor adoptMetric installs on a tile evaluator.
    void adoptMetric(const Eigen::MatrixXd* U, const Eigen::MatrixXd* S)
    {
        if (evaluator_) evaluator_->adoptMetric(U, S);
    }
private:
    std::vector<Eigen::Index> left_order_;
    std::vector<Eigen::Index> right_order_;
    Eigen::MatrixXd block_;
};

}  // namespace pairlocal
}  // namespace gpr

#endif  // GPR_ML_GP_PAIRLOCALKERNEL_H_
