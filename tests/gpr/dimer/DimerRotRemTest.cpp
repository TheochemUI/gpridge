#include "../../../data_types/EigenHelpers.h"
#include "../../../gpr/dimer/Dimer.h"
#include "gtest/gtest.h"

namespace gpr {
namespace tests {

class DimerProjectionTest : public ::testing::Test { };

// Test that a pure translational vector is completely removed.
TEST_F(DimerProjectionTest, PureTranslation)
{
    gpr::Coord R;
    R.resize(1, 3 * 3);  // A 3-atom system (e.g., water)
    gpr::coord::set(R, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(R, 0, 1, {0.95, 0.0, 0.0});
    gpr::coord::set(R, 0, 2, {0.0, 0.95, 0.0});

    // A step where every atom moves 0.5 Angstrom in the x-direction.
    Eigen::VectorXd step(9);
    step << 0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.0;

    double original_norm = step.norm();
    double removed_magnitude =
        dimer::project_out_rot_trans_with_feedback(R, step);

    EXPECT_NEAR(removed_magnitude, original_norm, 1e-9);
    EXPECT_NEAR(step.norm(), 0.0, 1e-9);
}

// Test that a pure rotational vector is completely removed.
TEST_F(DimerProjectionTest, PureRotation)
{
    gpr::Coord R;
    R.resize(1, 3 * 3);  // A 3-atom system
    gpr::coord::set(R, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(R, 0, 1, {1.0, 0.0, 0.0});
    gpr::coord::set(R, 0, 2, {0.0, 1.0, 0.0});

    // A step representing a small rotation around the z-axis
    Eigen::VectorXd step(9);
    step << 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, -0.1, 0.0, 0.0;

    double original_norm = step.norm();
    double removed_magnitude =
        dimer::project_out_rot_trans_with_feedback(R, step);

    EXPECT_NEAR(removed_magnitude, original_norm, 1e-9);
    EXPECT_NEAR(step.norm(), 0.0, 1e-9);
}

// Test that a pure internal (vibrational) motion is completely unaffected.
TEST_F(DimerProjectionTest, PureInternalMotion)
{
    gpr::Coord R;
    R.resize(1, 3 * 2);                          // A 2-atom system (diatomic)
    gpr::coord::set(R, 0, 0, {0.0, 0.0, -0.5});  // Atom 1
    gpr::coord::set(R, 0, 1, {0.0, 0.0, 0.5});   // Atom 2

    // A step representing a pure bond stretch.
    // This motion conserves center of mass and has zero angular momentum.
    Eigen::VectorXd step(6);
    step << 0.0, 0.0, -0.1,  // Atom 1 moves away
        0.0, 0.0, 0.1;       // Atom 2 moves away

    Eigen::VectorXd original_step = step;
    double original_norm = step.norm();

    double removed_magnitude =
        dimer::project_out_rot_trans_with_feedback(R, step);

    // The magnitude of the removed component should be zero.
    EXPECT_NEAR(removed_magnitude, 0.0, 1e-9);
    // The step vector should be unchanged.
    EXPECT_NEAR(step.norm(), original_norm, 1e-9);
    ASSERT_EQ(step.size(), original_step.size());
    for (int i = 0; i < step.size(); ++i) {
        EXPECT_NEAR(step(i), original_step(i), 1e-9);
    }
}

// Test that for a mixed motion, only the rot/trans components are removed.
TEST_F(DimerProjectionTest, MixedMotion)
{
    gpr::Coord R;
    R.resize(1, 3 * 2);  // A 2-atom system
    gpr::coord::set(R, 0, 0, {0.0, 0.0, -0.5});
    gpr::coord::set(R, 0, 1, {0.0, 0.0, 0.5});

    // A mixed step: translation in x + bond stretch
    Eigen::VectorXd translational_part(6);
    translational_part << 0.5, 0.0, 0.0, 0.5, 0.0, 0.0;

    Eigen::VectorXd internal_part(6);
    internal_part << 0.0, 0.0, -0.1, 0.0, 0.0, 0.1;

    Eigen::VectorXd step = translational_part + internal_part;

    double removed_magnitude =
        dimer::project_out_rot_trans_with_feedback(R, step);

    // The magnitude removed should match the norm of the translational part.
    EXPECT_NEAR(removed_magnitude, translational_part.norm(), 1e-9);
    // The final step vector should be equal to the internal part.
    ASSERT_EQ(step.size(), internal_part.size());
    for (int i = 0; i < step.size(); ++i) {
        EXPECT_NEAR(step(i), internal_part(i), 1e-9);
    }
}

// Test that the projection works correctly for a linear molecule
// (rank-deficient case).
TEST_F(DimerProjectionTest, LinearMolecule)
{
    gpr::Coord R;
    R.resize(1, 3 * 3);
    gpr::coord::set(R, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(R, 0, 1, {0.0, 0.0, 1.2});
    gpr::coord::set(R, 0, 2, {0.0, 0.0, -1.2});

    // A mixed step: translation in x + asymmetric stretch in z
    Eigen::VectorXd translational_part(9);
    translational_part << 0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.0;

    Eigen::VectorXd internal_part(9);
    internal_part << 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, -0.1;

    Eigen::VectorXd step = translational_part + internal_part;

    double removed_magnitude =
        dimer::project_out_rot_trans_with_feedback(R, step);

    // The magnitude removed should match the norm of the translational part.
    EXPECT_NEAR(removed_magnitude, translational_part.norm(), 1e-9);
    // The final step vector should be equal to the internal part.
    ASSERT_EQ(step.size(), internal_part.size());
    for (int i = 0; i < step.size(); ++i) {
        EXPECT_NEAR(step(i), internal_part(i), 1e-9);
    }
}

TEST_F(DimerProjectionTest, LinearAndPeriodicConstraintRanks)
{
    gpr::Coord R(1, 9);
    R << -1., 0., 0., 0., 0., 0., 2., 0., 0.;
    const Eigen::MatrixXd molecular = dimer::rigid_motion_basis(R);
    ASSERT_EQ(molecular.cols(), 5);
    EXPECT_LT(
        (molecular.transpose() * molecular - Eigen::MatrixXd::Identity(5, 5))
            .norm(),
        1e-12);
    const Eigen::MatrixXd periodic = dimer::rigid_motion_basis(R, false);
    ASSERT_EQ(periodic.cols(), 3);
    EXPECT_LT(
        (periodic.transpose() * periodic - Eigen::MatrixXd::Identity(3, 3))
            .norm(),
        1e-12);
}

TEST_F(DimerProjectionTest, PeriodicTranslationKeepsRotationRelativeToTheCell)
{
    gpr::Coord R(1, 6), force(1, 6), output;
    R << -0.5, 0., 0., 0.5, 0., 0.;
    force << 0., -0.1, 0., 0., 0.1, 0.;
    gpr::LBFGSInfo history;
    history.clear();
    gpr::TransitionParameters parameters{0.01, 0.05, 1.0};
    dimer::Dimer periodic(1e-3);
    periodic.setProjectRotations(false);
    periodic.translateWithForce(R, force, parameters, history, output);
    EXPECT_GT((output - R).norm(), 1e-6);
    EXPECT_NEAR(output(0, 1) + output(0, 4), 0.0, 1e-12);
    EXPECT_GT(output(0, 4), R(0, 4));
}

TEST_F(DimerProjectionTest, FirstTranslationDoesNotUseTheModeAsForceCurvature)
{
    // E = -x^2 + 25(y^2 + z^2). The mode curvature is -2, while
    // the reflected force points predominantly along curvature 50.
    gpr::Coord positions(1, 3), orientation(1, 3), force(1, 3);
    positions << 0.01, 0.05, 0.05;
    orientation << 1.0, 0.0, 0.0;
    force << 0.02, -2.5, -2.5;
    gpr::Coord expected(1, 3);
    expected << 0.0098, 0.025, 0.025;
    const gpr::TransitionParameters parameters{0.01, 10.0, 1.0};

    const auto check = [&](dimer::Dimer& dimer) {
        gpr::LBFGSInfo history;
        history.clear();
        gpr::Coord output;
        dimer.translate(positions, orientation, force, -2.0, parameters,
                        history, output);
        ASSERT_EQ(output.rows(), positions.rows());
        ASSERT_EQ(output.cols(), positions.cols());
        EXPECT_LT((output - expected).norm(), 1e-12);
        // A loose movement bound leaves the initialization scale observable.
        // Scaling this force by 1/2 would displace it by about 1.77.
        EXPECT_LT((output - positions).norm(), 0.04);
    };

    // Unbound, the step is rgmin's empty-memory step; a bound session
    // with no pairs yet must take the same first step.
    dimer::Dimer unbound(1e-3, true);
    check(unbound);
    gpr::optim::RgminStep session;
    dimer::Dimer bound(1e-3, true);
    bound.bindRgminTranslation(&session);
    check(bound);
}

}  // namespace tests
}  // namespace gpr
