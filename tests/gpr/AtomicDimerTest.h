/*
 * AtomicDimerTest.h
 *
 *  Created on: 18 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_GPR_ATOMICDIMERTEST_H_
#define TESTS_GPR_ATOMICDIMERTEST_H_

#include <gtest/gtest.h>

#include <cstddef>

#include "../../gpr/AtomicDimer.h"

namespace gpr {
namespace tests {

class AtomicDimerTest : public ::testing::Test {
public:
    AtomicDimerTest();
    virtual ~AtomicDimerTest();

    void defineStartPath(const gpr::Coord& R_latest_conv,
                         const gpr::Coord& orient_latest_conv,
                         const gpr::Coord& orient_init_gpr,
                         const gpr::Index_t outer_iter_idx,
                         gpr::Coord& R_previous, gpr::Coord& orient_previous,
                         gpr::Observation& middle_point, gpr::Coord& orient);
    bool isInterAtomicDistanceTooBig(const gpr::Coord& R_new,
                                     const gpr::Coord& R_all,
                                     gpr::Index_t& num_es1);
    void setObservedDataAndFitGPR(const gpr::Observation& observed_data);
    bool maybeSkipAccurateViaVariance(gpr::Observation& obs);
    double convergenceForceValue(const gpr::Observation& obs) const;
    bool updateTrustCenterFromOracleForce(
        const gpr::Observation& candidate_middle_point,
        const gpr::Coord& candidate_orient,
        gpr::Observation& best_middle_point, gpr::Coord& best_orient,
        double& best_force, gpr::Coord& R_previous,
        gpr::Coord& orient_previous);
    double performRotationAndTranslationWithGPR(
        const double stop_dimer_gp, gpr::Observation& middle_point,
        gpr::Coord& orient, gpr::Coord& R_latest_conv, gpr::Coord& R_previous,
        gpr::Coord& orient_latest_conv, gpr::Coord& orient_previous,
        gpr::Coord& R_new, gpr::Index_t& num_esmax, gpr::Index_t& num_es1,
        const size_t& outer_iter_idx);
    bool shouldAbortDegenerateProbeBurst(gpr::Index_t consecutive_probes,
                                         double alignment_abort_tol);
    void appendPhaseRecordForTest(double curvature);
    void clearDimerForTest();

    atmd::AtomicDimer dimer;

    double threshold;  // Epsilon for comparison operators.
};

} /* namespace tests */
} /* namespace gpr */

#endif /* TESTS_GPR_ATOMICDIMERTEST_H_ */
