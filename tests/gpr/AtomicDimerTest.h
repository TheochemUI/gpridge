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

    atmd::AtomicDimer dimer;

    double threshold;  // Epsilon for comparison operators.
};

} /* namespace tests */
} /* namespace gpr */

#endif /* TESTS_GPR_ATOMICDIMERTEST_H_ */
