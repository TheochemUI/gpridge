// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// The pair sum of the baseline, in its own translation unit so the build
// can drop errno and trapping semantics for the square root here alone:
// with them the compiler keeps a branch per pair and the pass stays scalar.

#include "PairSplineModel.h"

#include <cmath>

namespace gpr {
namespace neb {

void PairSplineModel::sumRange(List& list, std::size_t begin, std::size_t end,
                               double& e, double* gp) const
{
    if (begin >= end || table_.empty()) return;
    const double* __restrict X = xall_.data();
    const int* __restrict oi = list.oi.data();
    const int* __restrict oj = list.oj.data();
    const double* __restrict sx = list.sx.data();
    const double* __restrict sy = list.sy.data();
    const double* __restrict sz = list.sz.data();
    double* __restrict fx = list.fx.data();
    double* __restrict fy = list.fy.data();
    double* __restrict fz = list.fz.data();
    double* __restrict pe = list.pe.data();
    const double* __restrict coef = table_.front().data();
    const int n_intervals = static_cast<int>(table_.size());
    const double rmin2 = r_min_ * r_min_, rcut2 = r_cut_ * r_cut_;
    const double r_min = r_min_, inv_h = 1.0 / h_;
    // Pass 1 has no dependence between pairs: an out-of-range pair keeps a
    // valid table slot and a zero weight, every indirect load is an indexed
    // gather, and the energies land in scratch so no ordered reduction stops
    // the loop from vectorising.
    for (std::size_t k = begin; k < end; ++k) {
        const int a = oi[k];
        const int b = oj[k];
        const double dx = X[a] - X[b] + sx[k];
        const double dy = X[a + 1] - X[b + 1] + sy[k];
        const double dz = X[a + 2] - X[b + 2] + sz[k];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double r = std::sqrt(r2);
        const double t = (r - r_min) * inv_h;
        int idx = static_cast<int>(t);
        const bool ok = (r2 >= rmin2) & (r2 < rcut2) & (t >= 0.0) &
                        (idx < n_intervals);
        idx = ok ? idx : 0;
        const double w = ok ? 1.0 : 0.0;
        const double rs = ok ? r : 1.0;
        const double v = t - static_cast<double>(idx);
        const int c = 4 * idx;
        const double c0 = coef[c], c1 = coef[c + 1], c2 = coef[c + 2],
                     c3 = coef[c + 3];
        const double phi = c0 + v * (c1 + v * (c2 + v * c3));
        const double dphi = (c1 + v * (2.0 * c2 + 3.0 * c3 * v)) * inv_h;
        const double s = w * dphi / rs;
        pe[k] = w * phi;
        fx[k] = s * dx;
        fy[k] = s * dy;
        fz[k] = s * dz;
    }
    double esum = 0.0;
    if (!gp) {
        for (std::size_t k = begin; k < end; ++k) esum += pe[k];
        e += esum;
        return;
    }
    const int nm3 = static_cast<int>(3 * n_moving_);
    for (std::size_t k = begin; k < end; ++k) {
        esum += pe[k];
        double* gi = gp + oi[k];
        gi[0] += fx[k];
        gi[1] += fy[k];
        gi[2] += fz[k];
        if (oj[k] < nm3) {
            double* gj = gp + oj[k];
            gj[0] -= fx[k];
            gj[1] -= fy[k];
            gj[2] -= fz[k];
        }
    }
    e += esum;
}

}  // namespace neb
}  // namespace gpr
