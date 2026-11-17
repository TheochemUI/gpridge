// SPDX-License-Identifier: MIT

#ifndef MORSE
#define MORSE
/** @file
 * @brief Test-only pairwise Morse potential for platinum.
 *
 * This implementation follows the standard textbook definition
 * V(r) = D_e (1 - exp(-a(r-r_e)))^2 - D_e.  It is independent of the
 * former eOn test fixture.
 */
#include <cassert>
#include <cmath>

namespace gpr {
namespace tests {

/**
 * @brief Minimal pairwise Morse potential used by integration tests.
 */
class Morse {
public:
    Morse() { setParameters(0.7102, 1.6047, 2.8970, 9.5); }

    void force(long N, const double *R, const int *, double *F, double *U,
               double *variance, const double *box)
    {
        assert(box[0] > 0 && box[4] > 0 && box[8] > 0);
        *U = 0;
        for (int i = 0; i < N; i++) {
            F[3 * i] = 0;
            F[3 * i + 1] = 0;
            F[3 * i + 2] = 0;
        }

        for (int i = 0; i < N; i++) {
            for (int j = i + 1; j < N; j++) {
                double dx = R[3 * i] - R[3 * j];
                double dy = R[3 * i + 1] - R[3 * j + 1];
                double dz = R[3 * i + 2] - R[3 * j + 2];
                dx -= box[0] * std::floor(dx / box[0] + 0.5);
                dy -= box[4] * std::floor(dy / box[4] + 0.5);
                dz -= box[8] * std::floor(dz / box[8] + 0.5);
                const double distance = std::sqrt(dx * dx + dy * dy + dz * dz);
                assert(std::isnormal(distance));
                if (distance < cutoff_) {
                    double pair_force, pair_energy;
                    evaluate(distance, pair_energy, pair_force);
                    *U += pair_energy;
                    F[3 * i] += pair_force * dx / distance;
                    F[3 * i + 1] += pair_force * dy / distance;
                    F[3 * i + 2] += pair_force * dz / distance;
                    F[3 * j] -= pair_force * dx / distance;
                    F[3 * j + 1] -= pair_force * dy / distance;
                    F[3 * j + 2] -= pair_force * dz / distance;
                    *U -= energyCutoff_;
                }
            }
        }
        if (variance != nullptr) {
            *variance = 0.0;
        }
    }

    void setParameters(double De, double a, double re, double cutoff)
    {
        re_ = re;
        De_ = De;
        a_ = a;
        cutoff_ = cutoff;
        double cutoff_force;
        evaluate(cutoff, energyCutoff_, cutoff_force);
    }

private:
    void evaluate(double r, double &energy, double &force) const
    {
        const double d = 1 - std::exp(-a_ * (r - re_));
        energy = De_ * d * d - De_;
        force = 2 * De_ * d * (d - 1) * a_;
    }

    double re_;
    double De_;
    double cutoff_;
    double a_;
    double energyCutoff_;
};

} /* namespace tests */
} /* namespace gpr */

#endif
