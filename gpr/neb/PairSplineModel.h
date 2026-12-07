// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_NEB_PAIRSPLINEMODEL_H_
#define GPR_NEB_PAIRSPLINEMODEL_H_

#include <Eigen/Dense>
#include <array>
#include <vector>

#include "../auxiliary/MinImage.h"

namespace gpr {
namespace neb {

/**
 * @brief Pair-additive energy with a cubic B-spline radial function.
 *
 * E(x) = c + sum over pairs within the cutoff of phi(r), with phi a
 * linear combination of cardinal cubic B-splines on a uniform knot grid.
 * The weights are the posterior mean of a Bayesian linear model fitted
 * to every measured energy and gradient, which makes the model the mean
 * of a Gaussian process with a degenerate kernel. Pairs run over the
 * moving atoms and between moving and frozen atoms under the minimum
 * image convention of the cell; frozen-frozen pairs are a constant.
 *
 * The spline is multiplied by a C2 quintic envelope. The envelope and
 * its first two derivatives are zero at r_min and at the cutoff, and the
 * envelope is one beyond one knot spacing of either end (a quarter of
 * the span when the two shells would otherwise meet). Crossing either
 * radius does not jump the energy or the force.
 *
 * A Verlet list with a skin keeps the per-call cost at the listed pairs
 * between rebuilds. The lattice shift stored with each pair is the
 * minimum-image correction at the geometry being evaluated, and the
 * near/tail partition is the one taken at that same geometry. A reused
 * list recomputes the shift, including when every atom has returned to
 * the rebuild origin. A pair that would change near/tail membership
 * rebuilds the list, so the tail linear model is applied only to pairs
 * it was built for.
 */
class PairSplineModel {
public:
    PairSplineModel(Eigen::Index n_moving, Eigen::VectorXd frozen_positions,
                    const std::array<double, 9>& cell, double r_min,
                    double r_cut, double spacing);

    Eigen::Index nMoving() const noexcept
    {
        return n_moving_;
    }
    Eigen::Index nBasis() const noexcept
    {
        return n_basis_;
    }
    double cutoff() const noexcept
    {
        return r_cut_;
    }
    bool ready() const noexcept
    {
        return ready_;
    }
    int observations() const noexcept
    {
        return n_obs_;
    }

    /// Noise standard deviations of the energy and gradient rows.
    void setNoise(double energy_sigma, double gradient_sigma);
    /// Prior standard deviation of the weights and of their second
    /// differences along the knot grid.
    void setPrior(double weight_sigma, double curvature_sigma);
    /// Pairs beyond `split` are summed once per slot and held as a linear
    /// model until staleTail(), a list rebuild, a refit, or (when `refresh`
    /// is positive) an atom moving farther than `refresh` from that sum.
    /// A split of 0 evaluates every pair on every call.
    void setTailSplit(double split, double refresh);
    /// Marks the slot's tail sum for recomputation at the next evaluation.
    void staleTail(int slot);

    /// Accumulate one measurement into the normal equations.
    void observe(const Eigen::VectorXd& x, double energy,
                 const Eigen::VectorXd& gradient, int slot = 0);
    /// Solve for the weights. Returns false without enough rows.
    bool fit();
    /// Root-mean-square gradient residual of the retained measurements
    /// after the last fit (the fit quality on the force rows).
    double gradientResidual() const noexcept
    {
        return gradient_residual_;
    }

    /// Energy and, when requested, the gradient on every moving coordinate.
    /// `slot` names the neighbour list to reuse: callers that evaluate
    /// several geometries in turn, such as band images, keep one list each.
    double energy(const Eigen::VectorXd& x, Eigen::VectorXd* gradient,
                  int slot = 0) const;
    /// Energy restricted to the pairs that involve one of `atoms`, with the
    /// gradient on those atoms' coordinates written into `gradient` at the
    /// atoms' flat positions. The omitted pairs are constant while the
    /// other atoms stay put.
    double partialEnergy(const Eigen::VectorXd& x,
                         const std::vector<char>& atom_mask,
                         Eigen::VectorXd* gradient, int slot = 0) const;
    /// The same sum over the slot's flat arrays, from an index list of the
    /// pairs that touch a masked atom kept with the slot while the mask and
    /// the list stand; the gradient lands on every atom those pairs touch.
    double maskedEnergy(const Eigen::VectorXd& x,
                        const std::vector<char>& atom_mask,
                        Eigen::VectorXd* gradient, int slot = 0) const;
    /// Hessian block over the listed coordinates at x.
    Eigen::MatrixXd hessian(const Eigen::VectorXd& x,
                            const std::vector<Eigen::Index>& dofs,
                            int slot = 0) const;

    /// Radial function and its first two derivatives at r.
    void radial(double r, double& phi, double& dphi, double& d2phi) const;
    /// Smallest moving-moving or moving-frozen separation at x.
    double minimumSeparation(const Eigen::VectorXd& x) const;

private:
    struct Pair {
        int i;        // moving atom
        int j;        // moving atom index, or frozen index when frozen
        bool frozen;  // j indexes the frozen atoms
        Eigen::Vector3d shift;  // lattice shift so that x_i - x_j + shift is
                                // the minimum-image separation
        bool near = true;  // inside split+skin at the geometry that packed it
        int flat = 0;      // index of this pair in the flat sum
    };
    struct List {
        std::vector<Pair> pairs;  // every pair within the cutoff plus skin
        // The same pairs as flat arrays for the sum: coordinate offsets into
        // the moving-then-frozen buffer and the lattice shift. Pairs that can
        // enter the split radius come first; the n_near count bounds them.
        std::vector<int> oi, oj;
        std::vector<double> sx, sy, sz;
        std::size_t n_near = 0;
        // Pairs that touch an atom of masked_atoms, for maskedEnergy().
        std::vector<int> masked;
        std::vector<char> masked_atoms;
        Eigen::VectorXd positions;
        // Tail contributions evaluated at tail_positions with the weights of
        // tail_fit; reused while no atom moved past the tail refresh.
        Eigen::VectorXd tail_positions;
        Eigen::VectorXd tail_gradient;
        double tail_energy = 0.0;
        long tail_fit = -1;
    };
    List& ensureList(const Eigen::VectorXd& x, int slot) const;
    void rebuildList(const Eigen::VectorXd& x, List& list) const;
    /// Packs `pairs` into the flat sum, nearest to the split radius first,
    /// and records each pair's bucket and flat index.
    void packFlatPairs(const Eigen::VectorXd& x, List& list) const;
    /// Recomputes stored shifts at x. Returns false, without writing, when
    /// a pair would change near/tail membership so the caller rebuilds.
    /// A changed image updates that pair's flat shift and drops the cached
    /// tail. The neighbour membership and the rebuild origin stay when the
    /// partition does not change.
    bool refreshMinimumImage(const Eigen::VectorXd& x, List& list) const;
    /// Sums pairs [begin, end) of the list's flat arrays at the coordinates
    /// held in the moving-then-frozen buffer into e and, when given, gp.
    void sumRange(List& list, std::size_t begin, std::size_t end, double& e,
                  double* gp) const;
    /// Sums the listed pairs of the flat arrays the same way.
    void sumIndexed(const List& list, const std::vector<int>& index, double& e,
                    double* gp) const;
    /// Copies x in front of the frozen coordinates of the shared buffer.
    void loadCoordinates(const Eigen::VectorXd& x) const;
    bool separation(const Pair& p, const Eigen::VectorXd& x, Eigen::Vector3d& d,
                    double& r) const;
    void basis(double r, int& first, double* b, double* db, double* d2b) const;
    /// Quintic cutoff envelope and its first two radial derivatives.
    void envelope(double r, double& s, double& ds, double& d2s) const;
    /// Replace a radial value by its product with the cutoff envelope.
    void applyEnvelope(double r, double& phi, double& dphi,
                       double& d2phi) const;
    void features(const Eigen::VectorXd& x, Eigen::VectorXd& phi,
                  Eigen::MatrixXd& dphi, int slot) const;

    Eigen::Index n_moving_;
    Eigen::VectorXd frozen_;
    gpr::geometry::PairBox box_;
    std::array<double, 9> cell_{};
    double r_min_;
    double r_cut_;
    double h_;
    // Width of the quintic shell at each end of [r_min, r_cut].
    double switch_width_ = 0.0;
    Eigen::Index n_basis_;
    double skin_ = 1.0;
    double split_ = 0.0;
    double tail_refresh_ = 0.0;
    long fit_count_ = 0;
    mutable std::vector<List> lists_;
    // Moving coordinates followed by the frozen ones, so a pair's partner
    // is one offset whichever kind it is.
    mutable std::vector<double> xall_;
    mutable int list_builds_ = 0;
    mutable double list_seconds_ = 0.0;
    // 0 unknown, 1 cell list, 2 direct pairs. Chosen on the first periodic
    // rebuild: the cell list only when it returns the same pairs and the
    // same minimum-image shifts, and its neighbourhood is smaller than
    // half the cell. The direct list otherwise.
    mutable int list_method_ = 0;

public:
    int listBuilds() const noexcept
    {
        return list_builds_;
    }
    double listSeconds() const noexcept
    {
        return list_seconds_;
    }

private:
    double noise_energy_ = 1e-3;
    double noise_gradient_ = 1e-3;
    double prior_weight_ = 100.0;
    double prior_curvature_ = 0.5;
    // Unweighted normal equations of the energy rows (constant first) and
    // of the gradient rows (spline weights only).
    Eigen::MatrixXd ete_;
    Eigen::VectorXd ety_;
    Eigen::MatrixXd gtg_;
    Eigen::VectorXd gty_;
    Eigen::VectorXd weights_;  // constant first, then the spline weights
    // Piecewise cubic of the fitted radial function per knot interval, in
    // the fractional knot coordinate, for the evaluation paths.
    std::vector<std::array<double, 4>> table_;
    void tabulate();
    inline bool lookup(double r, double& phi, double& dphi,
                       double& d2phi) const;
    int n_obs_ = 0;
    bool ready_ = false;
    double gradient_residual_ = 0.0;
    double sum_g2_ = 0.0;
    Eigen::Index n_gradient_rows_ = 0;
};

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_PAIRSPLINEMODEL_H_
