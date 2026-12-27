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

    EXPECT_EQ(obs2.R.rows(), 2);
    EXPECT_EQ(obs2.R.cols(), 3);
    EXPECT_EQ(obs2.E.rows(), 2);
    EXPECT_EQ(obs2.E.cols(), 1);
    EXPECT_EQ(obs2.G.rows(), 2);
    EXPECT_EQ(obs2.G.cols(), 3);
}

TEST_F(ObservationTest, EraseRowKeepsSurfaceOrderAndEnergyLayout)
{
    for (bool row_energy: {false, true}) {
        Observation obs;
        obs.R.resize(3, 2);
        obs.R << 1, 2, 3, 4, 5, 6;
        obs.G = -obs.R;
        obs.E.resize(row_energy ? 1 : 3, row_energy ? 3 : 1);
        obs.E << 10, 20, 30;
        obs.eraseRow(-1);
        obs.eraseRow(3);
        obs.eraseRow(1);
        ASSERT_TRUE(obs.hasSurfaceShape(2, 2));
        EXPECT_EQ(obs.E.rows(), row_energy ? 1 : 2);
        EXPECT_EQ(obs.E.cols(), row_energy ? 2 : 1);
        EXPECT_EQ(obs.R(0, 0), 1);
        EXPECT_EQ(obs.R(1, 1), 6);
        EXPECT_EQ(obs.G, -obs.R);
        EXPECT_EQ(obs.E.data()[0], 10);
        EXPECT_EQ(obs.E.data()[1], 30);
        obs.eraseRow(0);
        EXPECT_EQ(obs.E(0, 0), 30);
        obs.eraseRow(0);
        EXPECT_TRUE(obs.hasSurfaceShape(0, 2));
    }
}

TEST_F(ObservationTest, EraseRejectsMisalignedDataBeforeChangingRows)
{
    Observation obs;
    obs.R.setZero(3, 2);
    obs.G.setZero(3, 2);
    obs.E.setZero(2, 1);
    EXPECT_THROW(obs.eraseRow(0), std::logic_error);
    EXPECT_EQ(obs.R.rows(), 3);
    EXPECT_EQ(obs.G.rows(), 3);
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
