#include "gtest/gtest.h"
#include "structures/Structures.h"

namespace gpr {
namespace tests {

class ObservationTest : public ::testing::Test {
public:
    ObservationTest() { }
    virtual ~ObservationTest() { }
};

TEST_F(ObservationTest, ResizeToMatch)
{
    Observation obs1, obs2;

    // Setup obs1 with dimensions: R(5,3), E(5,1), G(5,3)
    obs1.R.resize(5, 3);
    obs1.E.resize(5, 1);
    obs1.G.resize(5, 3);

    // Resize obs2 to have 2 rows, matching obs1's columns
    obs2.resizeToMatch(obs1, 2);

    EXPECT_EQ(obs2.R.getNumRows(), 2);
    EXPECT_EQ(obs2.R.getNumCols(), 3);
    EXPECT_EQ(obs2.E.getNumRows(), 2);
    EXPECT_EQ(obs2.E.getNumCols(), 1);
    EXPECT_EQ(obs2.G.getNumRows(), 2);
    EXPECT_EQ(obs2.G.getNumCols(), 3);
}

TEST_F(ObservationTest, CopyRow)
{
    Observation obs1, obs2;

    // Setup obs1 with data
    obs1.R.resize(3, 2);
    obs1.E.resize(3, 1);
    obs1.G.resize(3, 2);

    // Row 0: R=[0,1], E=[10], G=[100,101]
    obs1.R(0, 0) = 0;
    obs1.R(0, 1) = 1;
    obs1.E(0, 0) = 10;
    obs1.G(0, 0) = 100;
    obs1.G(0, 1) = 101;
    // Row 1: R=[2,3], E=[20], G=[200,201]
    obs1.R(1, 0) = 2;
    obs1.R(1, 1) = 3;
    obs1.E(1, 0) = 20;
    obs1.G(1, 0) = 200;
    obs1.G(1, 1) = 201;

    // Prepare obs2
    obs2.resizeToMatch(obs1, 2);

    // Copy obs1 row 1 to obs2 row 0
    obs2.copyRow(0, obs1, 1);

    // Check R
    EXPECT_EQ(obs2.R(0, 0), 2);
    EXPECT_EQ(obs2.R(0, 1), 3);
    // Check E
    EXPECT_EQ(obs2.E(0, 0), 20);
    // Check G
    EXPECT_EQ(obs2.G(0, 0), 200);
    EXPECT_EQ(obs2.G(0, 1), 201);
}

} /* namespace tests */
} /* namespace gpr */
