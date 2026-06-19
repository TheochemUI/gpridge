// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "NEBPath.h"
#include "IDPP.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace gpr {
namespace neb {

NEBPath::NEBPath(const Eigen::VectorXd& initial,
                 const Eigen::VectorXd& final_state, int n_images,
                 double spring_constant)
    : spring_constant_(spring_constant)
{
    int total = n_images + 2;  // including endpoints
    images_.resize(total);
    neb_forces_.resize(total);

    // Endpoint images
    images_[0].positions = initial;
    images_[0].is_endpoint = true;
    images_[total - 1].positions = final_state;
    images_[total - 1].is_endpoint = true;

    // Linear interpolation for intermediate images
    for (int i = 1; i < total - 1; ++i) {
        double t = static_cast<double>(i) / (total - 1);
        images_[i].positions = (1.0 - t) * initial + t * final_state;
        images_[i].gradient.resize(initial.size());
        images_[i].gradient.setZero();
    }

    for (auto& f : neb_forces_) {
        f.resize(initial.size());
        f.setZero();
    }
}

NEBPath::NEBPath(const EigenMatrix& image_positions, double spring_constant)
    : spring_constant_(spring_constant)
{
    if (image_positions.rows() < 2 || image_positions.cols() == 0) {
        throw std::invalid_argument(
            "NEBPath image_positions must contain at least two non-empty rows");
    }

    const int total = static_cast<int>(image_positions.rows());
    const int n_coords = static_cast<int>(image_positions.cols());
    images_.resize(total);
    neb_forces_.resize(total);

    for (int i = 0; i < total; ++i) {
        images_[i].positions = image_positions.row(i).transpose();
        images_[i].gradient = Eigen::VectorXd::Zero(n_coords);
        images_[i].is_endpoint = (i == 0 || i == total - 1);
    }

    for (auto& f : neb_forces_) {
        f = Eigen::VectorXd::Zero(n_coords);
    }
}

void NEBPath::initializeIDPP(int n_atoms, bool collective)
{
    int n_int = numIntermediate();
    if (n_int <= 0 || n_atoms <= 0) return;

    if (collective) {
        auto new_positions = collectiveIdppInterpolation(
            images_[0].positions, images_.back().positions,
            n_int, n_atoms, spring_constant_);
        for (int i = 0; i < n_int; ++i) {
            images_[i + 1].positions = new_positions[i];
        }
    } else {
        auto new_positions = idppInterpolation(
            images_[0].positions, images_.back().positions,
            n_int, n_atoms);
        for (int i = 0; i < n_int; ++i) {
            images_[i + 1].positions = new_positions[i];
        }
    }
}

void NEBPath::initializeSIDPP(int n_atoms, double alpha)
{
    int n_int = numIntermediate();
    if (n_int <= 0 || n_atoms <= 0) return;
    // The IDPP interpolation relaxes on the image-dependent-pair-potential
    // surface, whose spring is in normalized pair-distance units -- NOT the
    // physical NEB spring constant (eV/A). Feeding the NEB k_max (energy-
    // weighted, up to ~9.72) over-stiffens the IDPP relaxation and produces a
    // distorted initial path that drops the band into a higher-saddle basin.
    // Use the standard unit IDPP spring, decoupled from the NEB spring.
    constexpr double kIdppSpring = 1.0;
    auto new_positions = sidppInterpolation(
        images_[0].positions, images_.back().positions,
        n_int, n_atoms, kIdppSpring, alpha);
    for (int i = 0; i < n_int; ++i) {
        images_[i + 1].positions = new_positions[i];
    }
}

void NEBPath::initializeSIDPPGeodesic(int n_atoms, double alpha)
{
    int n_int = numIntermediate();
    if (n_int <= 0 || n_atoms <= 0) return;
    auto new_positions = geodesicSidppInterpolation(
        images_[0].positions, images_.back().positions,
        n_int, n_atoms, spring_constant_, alpha);
    for (int i = 0; i < n_int; ++i) {
        images_[i + 1].positions = new_positions[i];
    }
}

Eigen::VectorXd NEBPath::tangent(int i) const
{
    // Improved tangent estimate (Henkelman & Jonsson, JCP 113, 2000)
    if (i <= 0 || i >= numImages() - 1) {
        return Eigen::VectorXd::Zero(images_[0].positions.size());
    }

    Eigen::VectorXd tau_plus = images_[i + 1].positions - images_[i].positions;
    Eigen::VectorXd tau_minus = images_[i].positions - images_[i - 1].positions;

    double e_i = images_[i].energy;
    double e_plus = images_[i + 1].energy;
    double e_minus = images_[i - 1].energy;

    // Zero-norm fallback to tau_plus, matching eOn NEBTangent
    // normalizeTangent. The weighted-average branch can cancel to zero
    // at a strict extremum with symmetric |dE| and anti-parallel
    // position deltas; without the fallback Eigen normalize() produces
    // NaN and poisons F_perp downstream.
    auto safe_normalize = [&](Eigen::VectorXd tau) -> Eigen::VectorXd {
        double n = tau.norm();
        if (n > 1e-10) {
            tau /= n;
            return tau;
        }
        Eigen::VectorXd fb = tau_plus;
        double nf = fb.norm();
        if (nf > 1e-10) {
            fb /= nf;
        }
        return fb;
    };

    if (e_plus > e_i && e_i > e_minus) {
        return safe_normalize(tau_plus);
    } else if (e_plus < e_i && e_i < e_minus) {
        return safe_normalize(tau_minus);
    } else {
        double dE_max = std::max(std::abs(e_plus - e_i), std::abs(e_minus - e_i));
        double dE_min = std::min(std::abs(e_plus - e_i), std::abs(e_minus - e_i));

        Eigen::VectorXd tau;
        if (e_plus > e_minus) {
            tau = dE_max * tau_plus + dE_min * tau_minus;
        } else {
            tau = dE_min * tau_plus + dE_max * tau_minus;
        }
        return safe_normalize(tau);
    }
}

void NEBPath::computeNEBForces()
{
    // Energy-weighted variable spring constants. The constant-k
    // formulation lets images bunch together in low-energy basins
    // (the spring contracts equally everywhere; near the saddle the
    // chain is stretched by the climb force without compensating
    // stiffening). With variable k tied to image energy the springs
    // stiffen where the band needs cohesion (around high-energy
    // images, i.e. the saddle region) and slacken in the basins.
    //
    // Per-spring k between adjacent images j-1 and j:
    //   E_pair = max(E_j, E_{j-1})
    //   energy_range = E_max - E_ref
    //   if energy_range < 1e-10 or E_pair <= E_ref:
    //     k_pair = k_min
    //   else:
    //     alpha   = clamp((E_max - E_pair) / energy_range, 0, 1)
    //     k_pair  = (1 - alpha) * k_max + alpha * k_min
    // with k_max = spring_constant_, k_min = 0.1 * k_max,
    // E_ref = min(reactant.E, product.E), E_max = max over the path
    // including endpoints. Saddle-adjacent springs get k_max (alpha
    // = 0); basin-adjacent springs collapse to k_min (alpha = 1).
    //
    // Per-image NEB spring force with two distinct adjacent k's:
    //   F_spring(i) = (k_+ * d_+ - k_- * d_-) * tau
    // where k_+ is the spring between images i and i+1, k_- between
    // images i-1 and i.
    const int n = numImages();
    const double E_ref =
        std::min(images_[0].energy, images_[n - 1].energy);
    double E_max = E_ref;
    for (int i = 0; i < n; ++i) {
        E_max = std::max(E_max, images_[i].energy);
    }
    const double k_max = spring_constant_;
    const double k_min = (spring_constant_min_ >= 0.0)
                             ? spring_constant_min_
                             : 0.1 * k_max;
    const double energy_range = E_max - E_ref;

    auto kSpring = [&](int j) -> double {
        // Spring between images j-1 and j; j is the "upper" image
        // for index purposes. Valid for j in [1, n-1].
        const double E_pair =
            std::max(images_[j].energy, images_[j - 1].energy);
        if (energy_range < 1e-10) return k_min;
        if (E_pair <= E_ref) return k_min;
        double alpha = (E_max - E_pair) / energy_range;
        if (alpha < 0.0) alpha = 0.0;
        if (alpha > 1.0) alpha = 1.0;
        return (1.0 - alpha) * k_max + alpha * k_min;
    };

    for (int i = 1; i < n - 1; ++i) {
        Eigen::VectorXd tau = tangent(i);
        const Eigen::VectorXd& grad = images_[i].gradient;

        if (images_[i].is_climbing) {
            // Climbing image: invert parallel component
            // F_CI = -grad + 2*(grad . tau)*tau
            double grad_parallel = grad.dot(tau);
            neb_forces_[i] = -grad + 2.0 * grad_parallel * tau;
        } else {
            // Standard NEB: perpendicular true force + parallel spring force
            double grad_parallel = grad.dot(tau);
            Eigen::VectorXd F_perp = -grad + grad_parallel * tau;

            const double d_plus =
                (images_[i + 1].positions - images_[i].positions).norm();
            const double d_minus =
                (images_[i].positions - images_[i - 1].positions).norm();
            double F_spring;
            if (use_geometric_spring_) {
                // Geometric (cubic-potential) spring: U_s = (k/3)
                // sum ||R_{i+1}-R_i||^3 -> F_par = k*(d_n^2 - d_p^2)
                // tau. Perpendicular cancels exactly; K_eff = 4 k s
                // scales linearly in image spacing so dense meshes
                // auto-soften. Uses a SINGLE k (= spring_constant_,
                // the k_max) instead of the energy-weighted taper.
                F_spring = spring_constant_ *
                           (d_plus * d_plus - d_minus * d_minus);
            } else {
                const double k_plus = kSpring(i + 1);
                const double k_minus = kSpring(i);
                F_spring = k_plus * d_plus - k_minus * d_minus;
            }

            neb_forces_[i] = F_perp + F_spring * tau;
        }
    }
}

void NEBPath::enableClimbingImage()
{
    for (auto& img: images_) {
        img.is_climbing = false;
    }
    int hi = highestEnergyImageIndex();
    if (hi > 0 && hi < numImages() - 1) {
        images_[hi].is_climbing = true;
    }
}

int NEBPath::highestEnergyImageIndex() const
{
    int best = 1;
    double best_e = images_[1].energy;
    for (int i = 2; i < numImages() - 1; ++i) {
        if (images_[i].energy > best_e) {
            best_e = images_[i].energy;
            best = i;
        }
    }
    return best;
}

EigenMatrix NEBPath::intermediatePositions() const
{
    int n_int = numIntermediate();
    int n_coords = static_cast<int>(images_[0].positions.size());
    EigenMatrix R(n_int, n_coords);
    for (int i = 0; i < n_int; ++i) {
        R.row(i) = images_[i + 1].positions.transpose();
    }
    return R;
}

void NEBPath::setFromObservation(const Observation& obs, int start_image)
{
    for (Eigen::Index row = 0; row < obs.R.rows(); ++row) {
        int img_idx = start_image + static_cast<int>(row);
        if (img_idx >= 0 && img_idx < numImages()) {
            images_[img_idx].energy = obs.E(row, 0);
            images_[img_idx].gradient =
                obs.G.row(row).transpose().cast<double>();
            images_[img_idx].evaluated = true;
        }
    }
}

double NEBPath::maxSpacingDeviation() const
{
    const int N = numImages();
    if (N < 3) return 0.0;

    double total = 0.0;
    std::vector<double> seg(N - 1, 0.0);
    for (int i = 0; i < N - 1; ++i) {
        seg[i] =
            (images_[i + 1].positions - images_[i].positions).norm();
        total += seg[i];
    }
    if (total < 1e-30) return 0.0;
    const double h = total / static_cast<double>(N - 1);
    double max_dev = 0.0;
    for (int i = 0; i < N - 1; ++i) {
        max_dev = std::max(max_dev, std::abs(seg[i] - h) / h);
    }
    return max_dev;
}

double NEBPath::reparametrizeByArcLength()
{
    const int N = numImages();
    if (N < 3) return 0.0;
    const Eigen::Index dof = images_[0].positions.size();

    // Cumulative arc length along the current chain.
    std::vector<double> s(N, 0.0);
    for (int i = 1; i < N; ++i) {
        s[i] = s[i - 1] +
               (images_[i].positions - images_[i - 1].positions).norm();
    }
    const double L = s[N - 1];
    if (L < 1e-30) return 0.0;
    const double h = L / static_cast<double>(N - 1);

    // Pre-reparam spacing deviation. The post-reparam chain is by
    // construction uniform within fp tolerance, so returning the
    // pre-reparam value is the meaningful number for callers gating
    // on "do we even need to reparam?".
    double max_dev = 0.0;
    for (int i = 0; i < N - 1; ++i) {
        max_dev = std::max(max_dev, std::abs((s[i + 1] - s[i]) - h) / h);
    }

    // Snapshot original positions before resampling so the
    // interpolation reads pre-reparam positions even after we start
    // overwriting in place.
    std::vector<Eigen::VectorXd> orig(N);
    for (int i = 0; i < N; ++i) orig[i] = images_[i].positions;

    // Piecewise-linear resampling: for interior image j, locate
    // segment [k, k+1] with s[k] <= s_target_j < s[k+1] and linearly
    // interpolate. Endpoint segments are exact (s[0] = 0, s[N-1] = L)
    // so j=1 and j=N-2 are not edge cases.
    for (int j = 1; j < N - 1; ++j) {
        const double s_target = j * h;
        int k = 0;
        while (k < N - 2 && s[k + 1] < s_target) ++k;
        const double denom = s[k + 1] - s[k];
        const double alpha =
            (denom > 1e-30) ? (s_target - s[k]) / denom : 0.0;
        images_[j].positions = orig[k] + alpha * (orig[k + 1] - orig[k]);
        images_[j].energy = 0.0;
        if (images_[j].gradient.size() == dof) {
            images_[j].gradient.setZero();
        }
        images_[j].evaluated = false;
    }

    // The cached NEB forces are now stale (positions moved); zero
    // them so a caller that forgets to call computeNEBForces() gets a
    // visibly-broken zero step rather than a silently wrong stale one.
    for (int i = 1; i < N - 1; ++i) {
        if (neb_forces_[i].size() == dof) {
            neb_forces_[i].setZero();
        }
    }

    return max_dev;
}

double NEBPath::reparametrizeByArcLengthAnchored(int anchor_index)
{
    const int N = numImages();
    if (N < 3) return 0.0;
    if (anchor_index <= 0 || anchor_index >= N - 1) {
        return reparametrizeByArcLength();
    }
    const Eigen::Index dof = images_[0].positions.size();
    const double pre_deviation = maxSpacingDeviation();

    auto invalidateMovedImage = [&](int idx) {
        images_[idx].energy = 0.0;
        if (images_[idx].gradient.size() == dof) {
            images_[idx].gradient.setZero();
        } else {
            images_[idx].gradient = Eigen::VectorXd::Zero(dof);
        }
        images_[idx].evaluated = false;
    };

    auto reparametrizeRange = [&](int first, int last) {
        const int segments = last - first;
        if (segments <= 1) return;

        std::vector<double> s(segments + 1, 0.0);
        std::vector<Eigen::VectorXd> orig(segments + 1);
        for (int j = 0; j <= segments; ++j) {
            orig[j] = images_[first + j].positions;
            if (j > 0) {
                s[j] = s[j - 1] + (orig[j] - orig[j - 1]).norm();
            }
        }
        const double L = s[segments];
        if (!(L > 0.0)) return;
        const double h = L / static_cast<double>(segments);

        for (int j = 1; j < segments; ++j) {
            const double s_target = static_cast<double>(j) * h;
            int k = 0;
            while (k < segments - 1 && s[k + 1] < s_target) ++k;
            const double denom = s[k + 1] - s[k];
            const double alpha =
                (denom > 0.0) ? (s_target - s[k]) / denom : 0.0;
            const int image_idx = first + j;
            images_[image_idx].positions =
                orig[k] + alpha * (orig[k + 1] - orig[k]);
            invalidateMovedImage(image_idx);
        }
    };

    reparametrizeRange(0, anchor_index);
    reparametrizeRange(anchor_index, N - 1);

    for (int i = 1; i < N - 1; ++i) {
        if (neb_forces_[i].size() == dof) {
            neb_forces_[i].setZero();
        }
    }

    return pre_deviation;
}

}  // namespace neb
}  // namespace gpr
