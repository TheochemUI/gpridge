//
//  CuH2PotTest.h
//  gpr_dimer
//

#ifndef CuH2PotTest_hpp
#define CuH2PotTest_hpp

#include <gtest/gtest.h>

#include "../../../gpr/potentials/PotentialWrapper.h"
#include "../../../managers/io/FileManager.h"
// rgpot's Fortran 2018 kernel carries the CuH2Pot name under
// rgpot::fortranpots; older rgpot ships the legacy header. Support both,
// matching the main drivers' __has_include gate.
#if __has_include("rgpot/CuH2/CuH2Pot.hpp")
#include "rgpot/CuH2/CuH2Pot.hpp"
namespace gpr::tests::detail {
using TestCuH2Pot = rgpot::CuH2Pot;
}
#else
#include "rgpot/fortran/FortranPots.hpp"
namespace gpr::tests::detail {
using TestCuH2Pot = rgpot::fortranpots::CuH2Pot;
}
#endif

namespace gpr {
namespace tests {

class CuH2PotTest : public ::testing::Test {
protected:
    CuH2PotTest();
    ~CuH2PotTest();

    detail::TestCuH2Pot cuh2;
    io::FileManager io_manager;
    double threshold;
};

} /* namespace tests */
} /* namespace gpr */

#endif /* CuH2PotTest_hpp */
