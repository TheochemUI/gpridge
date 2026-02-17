//
//  CuH2PotTest.h
//  gpr_dimer
//

#ifndef CuH2PotTest_hpp
#define CuH2PotTest_hpp

#include <gtest/gtest.h>

#include "../../../gpr/potentials/PotentialWrapper.h"
#include "../../../managers/io/FileManager.h"
#include "rgpot/CuH2/CuH2Pot.hpp"

namespace gpr {
namespace tests {

class CuH2PotTest : public ::testing::Test {
protected:
    CuH2PotTest();
    ~CuH2PotTest();

    rgpot::CuH2Pot cuh2;
    io::FileManager io_manager;
    double threshold;
};

} /* namespace tests */
} /* namespace gpr */

#endif /* CuH2PotTest_hpp */
