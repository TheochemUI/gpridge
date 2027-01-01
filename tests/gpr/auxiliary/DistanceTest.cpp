/*
 * DistanceTest.cpp
 *
 *  Created on: 30 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "DistanceTest.h"

#include <cmath>
#include <limits>
#include <set>
#include <vector>

#include "data_types/EigenHelpers.h"
#include "gpr/auxiliary/IRAAlign.h"

#ifdef USE_HIGHS
#include "Highs.h"
#endif

namespace gpr {
namespace tests {
using aux::calculate_aligned_rmsd;

DistanceTest::DistanceTest()
{
    threshold = 1e3 * DBL_EPSILON;  // The reference values in F_rot_ref
                                    // are taken from the Matlab code.
                                    // Due to difference in the precision
                                    // between C++ and Matlab, we are
                                    // scaling the threshold by 1e3.

    conf_info.atoms_froz_active.positions.resize(1, 26 * 3);
    conf_info.atoms_froz_active.type.resize(1, 26);
    conf_info.atoms_mov.type.resize(1, 2);
    conf_info.pairtype.resize(2, 2);

    io_manager.readFromPlainFile(
        "tests/reference/gpr/auxiliary/ConfigurationFrozen.dat",
        conf_info.atoms_froz_active.positions);

    conf_info.atoms_mov.type.setConstant(0);
    conf_info.atoms_froz_active.type.setConstant(1);

    conf_info.pairtype(0, 0) = 0;
    conf_info.pairtype(0, 1) = 1;
    conf_info.pairtype(1, 0) = 1;
    conf_info.pairtype(1, 1) = EMPTY;

    conf_info.n_pt = 2;
}

void DistanceTest::setup_local_conf(AtomsConfiguration& conf, Index_t num_atoms,
                                    const std::vector<Index_t>& types)
{
    conf.atoms_mov.type.resize(1, num_atoms);
    for (Index_t i = 0; i < num_atoms; ++i) {
        conf.atoms_mov.type(0, i) = types[i];
    }
}

DistanceTest::~DistanceTest() { }

TEST_F(DistanceTest, DistMax1Dlog)
{
    gpr::Coord x1, x2;
    gpr::FieldMatrixd dist;
    std::vector<double> dist_ref;

    x1.resize(1, 2 * 3);
    x2.resize(6, 2 * 3);
    dist_ref.resize(6);

    x1(0, 0) = 8.984799577839603;  // .x
    x1(0, 1) = 9.946773537381196;  // .y
    x1(0, 2) = 7.883158760864689;  // .z
    x1(0, 3) = 7.648053020353811;  // .x
    x1(0, 4) = 9.947018098632240;  // .y
    x1(0, 5) = 7.884341447664946;  // .z

    x2(0, 0) = 8.982373164830571;  // .x
    x2(0, 1) = 9.937230835772036;  // .y
    x2(0, 2) = 7.894416323850492;  // .z
    x2(0, 3) = 7.652483227274959;  // .x
    x2(0, 4) = 9.955905494573976;  // .y
    x2(0, 5) = 7.877879589983660;  // .z
                                   //
    x2(1, 0) = 8.978562773030582;  // .x
    x2(1, 1) = 9.932116280672286;  // .y
    x2(1, 2) = 7.898827614144257;  // .z
    x2(1, 3) = 7.648887496635559;  // .x
    x2(1, 4) = 9.955170515128863;  // .y
    x2(1, 5) = 7.872742150466696;  // .z
                                   //
    x2(2, 0) = 8.976993347159784;  // .x
    x2(2, 1) = 9.935874361177897;  // .y
    x2(2, 2) = 7.894533919329630;  // .z
    x2(2, 3) = 7.644176926015588;  // .x
    x2(2, 4) = 9.955573130196294;  // .y
    x2(2, 5) = 7.878193601315998;  // .z
                                   //
    x2(3, 0) = 8.982700234844764;  // .x
    x2(3, 1) = 9.938213927286730;  // .y
    x2(3, 2) = 7.892109355815186;  // .z
    x2(3, 3) = 7.643018372071518;  // .x
    x2(3, 4) = 9.956281713287362;  // .y
    x2(3, 5) = 7.875909963059283;  // .z
                                   //
    x2(4, 0) = 8.989491283507103;  // .x
    x2(4, 1) = 9.936555712126957;  // .y
    x2(4, 2) = 7.892532513641982;  // .z
    x2(4, 3) = 7.645972793452610;  // .x
    x2(4, 4) = 9.955825824010615;  // .y
    x2(4, 5) = 7.876166184685688;  // .z
                                   //
    x2(5, 0) = 8.983330780846810;  // .x
    x2(5, 1) = 9.944154132051644;  // .y
    x2(5, 2) = 7.875729042237787;  // .z
    x2(5, 3) = 7.650585914617185;  // .x
    x2(5, 4) = 9.929441987442432;  // .y
    x2(5, 5) = 7.882144032513800;  // .z

    dist_ref = {0.005675600658215, 0.008024540882219, 0.005889796208082,
                0.004873773574595, 0.006608214559330, 0.007841185655827};

    distance.dist_max1Dlog(x1, x2, conf_info, dist);

    for (gpr::Index_t n = 0; n < dist.size(); ++n) {
        EXPECT_LE(std::fabs(dist(0, n) - dist_ref[n]), threshold)
            << "Elements of the matrix are not equal to the expected ones.";
    }
}

TEST_F(DistanceTest, DistAt)
{
    gpr::Coord x1;
    gpr::Coord x2;
    gpr::FieldMatrixd lengthscale;
    gpr::FieldMatrixd dist;
    gpr::FieldMatrixd dist_ref(6, 6);

    x1.resize(6, 2 * 3);
    x2.resize(6, 2 * 3);
    dist.resize(5, 5);
    lengthscale.resize(1, 1);

    gpr::coord::set(x1, 0, 0,
                    {8.982373164830571, 9.937230835772036, 7.894416323850492});
    gpr::coord::set(x1, 1, 0,
                    {8.978562773030582, 9.932116280672286, 7.898827614144257});
    gpr::coord::set(x1, 2, 0,
                    {8.976993347159784, 9.935874361177897, 7.894533919329630});
    gpr::coord::set(x1, 3, 0,
                    {8.982700234844764, 9.938213927286730, 7.892109355815186});
    gpr::coord::set(x1, 4, 0,
                    {8.989491283507103, 9.936555712126957, 7.892532513641982});
    gpr::coord::set(x1, 5, 0,
                    {8.983330780846810, 9.944154132051644, 7.875729042237787});

    gpr::coord::set(x1, 0, 1,
                    {7.652483227274959, 9.955905494573976, 7.877879589983660});
    gpr::coord::set(x1, 1, 1,
                    {7.648887496635559, 9.955170515128863, 7.872742150466696});
    gpr::coord::set(x1, 2, 1,
                    {7.644176926015588, 9.955573130196294, 7.878193601315998});
    gpr::coord::set(x1, 3, 1,
                    {7.643018372071518, 9.956281713287362, 7.875909963059283});
    gpr::coord::set(x1, 4, 1,
                    {7.645972793452610, 9.955825824010615, 7.876166184685688});
    gpr::coord::set(x1, 5, 1,
                    {7.650585914617185, 9.929441987442432, 7.882144032513800});

    gpr::coord::set(x2, 0, 0,
                    {8.982373164830571, 9.937230835772036, 7.894416323850492});
    gpr::coord::set(x2, 1, 0,
                    {8.978562773030582, 9.932116280672286, 7.898827614144257});
    gpr::coord::set(x2, 2, 0,
                    {8.976993347159784, 9.935874361177897, 7.894533919329630});
    gpr::coord::set(x2, 3, 0,
                    {8.982700234844764, 9.938213927286730, 7.892109355815186});
    gpr::coord::set(x2, 4, 0,
                    {8.989491283507103, 9.936555712126957, 7.892532513641982});
    gpr::coord::set(x2, 5, 0,
                    {8.983330780846810, 9.944154132051644, 7.875729042237787});

    gpr::coord::set(x2, 0, 1,
                    {7.652483227274959, 9.955905494573976, 7.877879589983660});
    gpr::coord::set(x2, 1, 1,
                    {7.648887496635559, 9.955170515128863, 7.872742150466696});
    gpr::coord::set(x2, 2, 1,
                    {7.644176926015588, 9.955573130196294, 7.878193601315998});
    gpr::coord::set(x2, 3, 1,
                    {7.643018372071518, 9.956281713287362, 7.875909963059283});
    gpr::coord::set(x2, 4, 1,
                    {7.645972793452610, 9.955825824010615, 7.876166184685688});
    gpr::coord::set(x2, 5, 1,
                    {7.650585914617185, 9.929441987442432, 7.882144032513800});

    lengthscale(0, 0) = 1.;

    dist_ref(0, 0) = 0.;
    dist_ref(0, 1) = 0.003953892010280;
    dist_ref(0, 2) = 0.004070202425876;
    dist_ref(0, 3) = 0.008460855559739;
    dist_ref(0, 4) = 0.011285766759530;
    dist_ref(0, 5) = 0.014672259642108;
    dist_ref(1, 0) = 0.003953892010280;
    dist_ref(1, 1) = 0.;
    dist_ref(1, 2) = 0.004423202945557;
    dist_ref(1, 3) = 0.009080320379056;
    dist_ref(1, 4) = 0.011918448534057;
    dist_ref(1, 5) = 0.016476334213804;
    dist_ref(2, 0) = 0.004070202425876;
    dist_ref(2, 1) = 0.004423202945557;
    dist_ref(2, 2) = 0.;
    dist_ref(2, 3) = 0.005989481708574;
    dist_ref(2, 4) = 0.009472766608845;
    dist_ref(2, 5) = 0.014771352424969;
    dist_ref(3, 0) = 0.008460855559739;
    dist_ref(3, 1) = 0.009080320379056;
    dist_ref(3, 2) = 0.005989481708574;
    dist_ref(3, 3) = 0.;
    dist_ref(3, 4) = 0.003964897696479;
    dist_ref(3, 5) = 0.015433995102774;
    dist_ref(4, 0) = 0.011285766759530;
    dist_ref(4, 1) = 0.011918448534057;
    dist_ref(4, 2) = 0.009472766608845;
    dist_ref(4, 3) = 0.003964897696479;
    dist_ref(4, 4) = 0.;
    dist_ref(4, 5) = 0.016861382029173;
    dist_ref(5, 0) = 0.014672259642108;
    dist_ref(5, 1) = 0.016476334213804;
    dist_ref(5, 2) = 0.014771352424969;
    dist_ref(5, 3) = 0.015433995102774;
    dist_ref(5, 4) = 0.016861382029173;
    dist_ref(5, 5) = 0.;

    distance.dist_at(x1, x2, conf_info, lengthscale, dist);

    for (gpr::Index_t n = 0; n < dist.rows(); ++n) {
        for (gpr::Index_t m = 0; m < dist.cols(); ++m) {
            EXPECT_LE(std::fabs(dist(n, m) - dist_ref(n, m)), threshold)
                << "Elements of the matrix are not equal to the expected ones.";
        }
    }
}

TEST_F(DistanceTest, DistAtSkipsEmptyMovingPairtype)
{
    AtomsConfiguration empty_pair;
    empty_pair.atoms_mov.type.resize(1, 2);
    empty_pair.atoms_mov.type.setConstant(0);
    empty_pair.atoms_froz_active.type.resize(1, 0);
    empty_pair.atoms_froz_active.positions.resize(1, 0);
    empty_pair.pairtype.resize(1, 1);
    empty_pair.pairtype(0, 0) = EMPTY;
    empty_pair.n_pt = 1;

    AtomsConfiguration active_pair = empty_pair;
    active_pair.pairtype(0, 0) = 0;

    gpr::Coord x1(1, 6);
    gpr::Coord x2(1, 6);
    x1 << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    x2 << 0.0, 0.0, 0.0, 2.0, 0.0, 0.0;

    gpr::FieldMatrixd lengthscale(1, 1);
    lengthscale(0, 0) = 1.0;

    gpr::FieldMatrixd dist_empty;
    gpr::FieldMatrixd dist_active;
    distance.dist_at(x1, x2, empty_pair, lengthscale, dist_empty);
    distance.dist_at(x1, x2, active_pair, lengthscale, dist_active);

    ASSERT_EQ(dist_empty.rows(), 1);
    ASSERT_EQ(dist_empty.cols(), 1);
    EXPECT_EQ(dist_empty(0, 0), 0.0);
    EXPECT_GT(dist_active(0, 0), 0.0);
}

TEST_F(DistanceTest, DistAtVecReconstructsScalarDistance)
{
    gpr::Coord x1;
    gpr::Coord x2;
    gpr::FieldMatrixd lengthscale;
    gpr::FieldMatrixd dist_scalar;
    std::vector<gpr::FieldMatrixd> dist_by_pairtype;

    x1.resize(3, 2 * 3);
    x2.resize(4, 2 * 3);
    lengthscale.resize(1, 2);
    lengthscale(0, 0) = 0.8;
    lengthscale(0, 1) = 1.7;

    gpr::coord::set(x1, 0, 0, {8.1, 9.2, 7.3});
    gpr::coord::set(x1, 0, 1, {7.1, 9.7, 8.0});
    gpr::coord::set(x1, 1, 0, {8.4, 9.0, 7.8});
    gpr::coord::set(x1, 1, 1, {7.5, 9.4, 8.3});
    gpr::coord::set(x1, 2, 0, {8.7, 9.5, 7.1});
    gpr::coord::set(x1, 2, 1, {7.2, 9.1, 8.6});

    gpr::coord::set(x2, 0, 0, {8.0, 9.3, 7.4});
    gpr::coord::set(x2, 0, 1, {7.0, 9.8, 8.1});
    gpr::coord::set(x2, 1, 0, {8.2, 8.9, 7.9});
    gpr::coord::set(x2, 1, 1, {7.7, 9.5, 8.4});
    gpr::coord::set(x2, 2, 0, {8.8, 9.4, 7.2});
    gpr::coord::set(x2, 2, 1, {7.3, 9.2, 8.7});
    gpr::coord::set(x2, 3, 0, {8.5, 9.6, 7.6});
    gpr::coord::set(x2, 3, 1, {7.6, 9.0, 8.2});

    distance.dist_at(x1, x2, conf_info, lengthscale, dist_scalar);
    distance.dist_at_vec(x1, x2, conf_info, lengthscale, dist_by_pairtype);

    ASSERT_EQ(dist_by_pairtype.size(),
              static_cast<std::size_t>(conf_info.n_pt));
    for (const auto& component: dist_by_pairtype) {
        ASSERT_EQ(component.rows(), dist_scalar.rows());
        ASSERT_EQ(component.cols(), dist_scalar.cols());
    }

    const double tol = 64.0 * std::numeric_limits<double>::epsilon();
    for (Eigen::Index n = 0; n < dist_scalar.rows(); ++n) {
        for (Eigen::Index m = 0; m < dist_scalar.cols(); ++m) {
            double reconstructed_sq = 0.0;
            for (const auto& component: dist_by_pairtype)
                reconstructed_sq -= component(n, m);
            const double scalar_sq = dist_scalar(n, m) * dist_scalar(n, m);
            EXPECT_NEAR(reconstructed_sq, scalar_sq,
                        tol * std::max(1.0, scalar_sq));
        }
    }
}

TEST_F(DistanceTest, MinDistInteratomic)
{
    gpr::Coord x;
    gpr::FieldMatrixd dist;
    gpr::FieldMatrixd dist_ref(1, 2);

    x.resize(1, 3 * 2);

    gpr::coord::set(x, 0, 0,
                    {8.982538896311098, 9.937443825779654, 7.894092264564180});
    gpr::coord::set(x, 0, 1,
                    {7.652281581062163, 9.955691736800297, 7.877995340784432});

    dist_ref(0, 0) = 1.330479846515945;
    dist_ref(0, 1) = 1.330479846515945;

    distance.mindist_interatomic(x, conf_info, dist);

    for (gpr::Index_t n = 0; n < dist.rows(); ++n) {
        for (gpr::Index_t m = 0; m < dist.cols(); ++m) {
            EXPECT_LE(std::fabs(dist(n, m) - dist_ref(n, m)), threshold)
                << "Elements of the matrix are not equal to the expected ones.";
        }
    }
}

TEST_F(DistanceTest, RotationalInvarianceNoPermute)
{
    gpr::Coord x1, x2;
    x1.resize(1, 3 * 3);
    x2.resize(1, 3 * 3);
    // Define the original atomic coordinates
    gpr::coord::set(x1, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(x1, 0, 1, {1.0, 0.0, 0.0});
    gpr::coord::set(x1, 0, 2, {0.0, 1.0, 0.0});
    // Define the rotated atomic coordinates
    gpr::coord::set(x2, 0, 0, {0.0, 0.0, 0.0});   // Rotated Atom 1
    gpr::coord::set(x2, 0, 1, {0.0, 1.0, 0.0});   // Rotated Atom 2
    gpr::coord::set(x2, 0, 2, {-1.0, 0.0, 0.0});  // Rotated Atom 3
    // Define the atom types and configuration
    AtomsConfiguration conf_info;
    conf_info.atoms_mov.type.resize(1, 3);
    conf_info.atoms_mov.type(0, 0) = 0;  // Type of Atom 1
    conf_info.atoms_mov.type(0, 1) = 1;  // Type of Atom 2
    conf_info.atoms_mov.type(0, 2) = 0;  // Type of Atom 3
    conf_info.n_pt = 3;
    conf_info.pairtype.resize(2, 2);
    conf_info.pairtype.setConstant(EMPTY);
    conf_info.pairtype(0, 0) = 0;
    conf_info.pairtype(0, 1) = 1;
    conf_info.pairtype(1, 0) = 1;
    conf_info.pairtype(1, 1) = 2;
    gpr::FieldMatrixd lengthscale(1, 1);
    lengthscale.setConstant(1.0);
    FieldMatrixd dist;
    distance.dist_at(x1, x2, conf_info, lengthscale, dist);
    ASSERT_NEAR(dist(0, 0), 0.0, 1e-9);
}

TEST_F(DistanceTest, RotationalInvarianceWithPermutations)
/* nice idea, but breaks the GP pretty badly, need to do more */
{
    gpr::Coord x1_orig, x2_orig;
    x1_orig.resize(1, 3 * 3);
    x2_orig.resize(1, 3 * 3);

    // Define the original atomic coordinates.
    gpr::coord::set(x1_orig, 0, 0, {0.0, 0.0, 0.0});  // Atom 0 (type 0)
    gpr::coord::set(x1_orig, 0, 1, {1.0, 0.0, 0.0});  // Atom 1 (type 1)
    gpr::coord::set(x1_orig, 0, 2, {0.0, 1.0, 0.0});  // Atom 2 (type 0)

    // Define the rotated AND permuted atomic coordinates.
    gpr::coord::set(x2_orig, 0, 0,
                    {-1.0, 0.0, 0.0});  // Rotated position of original Atom 2
    gpr::coord::set(x2_orig, 0, 1,
                    {0.0, 1.0, 0.0});  // Rotated position of original Atom 1
    gpr::coord::set(x2_orig, 0, 2,
                    {0.0, 0.0, 0.0});  // Rotated position of original Atom 0

    // Define the atom types and configuration.
    AtomsConfiguration conf_info;
    conf_info.atoms_mov.type.resize(1, 3);
    conf_info.atoms_mov.type(0, 0) = 0;  // Type of Atom 1
    conf_info.atoms_mov.type(0, 1) = 1;  // Type of Atom 2
    conf_info.atoms_mov.type(0, 2) = 0;  // Type of Atom 3

    auto canonical1 =
        aux::get_canonical_configuration(x1_orig, conf_info.atoms_mov.type);
    auto canonical2 =
        aux::get_canonical_configuration(x2_orig, conf_info.atoms_mov.type);

    gpr::Coord& x1_canonical = canonical1.first;
    gpr::Coord& x2_canonical = canonical2.first;

    // The canonicalization should reorder the types as well.
    // Update conf_info to reflect the new canonical order for atom types.
    conf_info.atoms_mov.type = canonical1.second;

    conf_info.n_pt = 3;
    conf_info.pairtype.resize(2, 2);
    conf_info.pairtype.setConstant(EMPTY);
    conf_info.pairtype(0, 0) = 0;
    conf_info.pairtype(0, 1) = 1;
    conf_info.pairtype(1, 0) = 1;
    conf_info.pairtype(1, 1) = 2;

    gpr::FieldMatrixd lengthscale(1, 1);
    lengthscale.setConstant(1.0);

    FieldMatrixd dist;
    distance.dist_at(x1_canonical, x2_canonical, conf_info, lengthscale, dist);

    ASSERT_NEAR(dist(0, 0), 0.0, 1e-9);
}

TEST_F(DistanceTest, RmsdIdentity)
{
    gpr::Coord x;
    x.resize(1, 3 * 3);
    gpr::coord::set(x, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(x, 0, 1, {1.5, 0.0, 0.0});
    gpr::coord::set(x, 0, 2, {0.0, 1.2, 0.5});

    double rmsd = calculate_aligned_rmsd(x, x);
    EXPECT_NEAR(rmsd, 0.0, 1e-9);
}

TEST_F(DistanceTest, RmsdTranslationalInvariance)
{
    gpr::Coord x1, x2;
    x1.resize(1, 3 * 3);
    x2.resize(1, 3 * 3);

    // Original configuration
    gpr::coord::set(x1, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(x1, 0, 1, {1.5, 0.0, 0.0});
    gpr::coord::set(x1, 0, 2, {0.0, 1.2, 0.5});

    // Translated configuration
    const Eigen::Vector3d translation_vec(10.0, -5.0, 2.5);
    gpr::coord::set(x2, 0, 0, gpr::coord::at(x1, 0, 0) + translation_vec);
    gpr::coord::set(x2, 0, 1, gpr::coord::at(x1, 0, 1) + translation_vec);
    gpr::coord::set(x2, 0, 2, gpr::coord::at(x1, 0, 2) + translation_vec);

    double rmsd = calculate_aligned_rmsd(x1, x2);
    EXPECT_NEAR(rmsd, 0.0, 1e-9);
}

TEST_F(DistanceTest, RmsdTranslationalInvarianceWithTypes)
{
    gpr::Coord x1, x2;
    x1.resize(1, 3 * 3);
    x2.resize(1, 3 * 3);

    // Original configuration
    gpr::coord::set(x1, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(x1, 0, 1, {1.5, 0.0, 0.0});
    gpr::coord::set(x1, 0, 2, {0.0, 1.2, 0.5});

    // Translated configuration
    const Eigen::Vector3d translation_vec(10.0, -5.0, 2.5);
    gpr::coord::set(x2, 0, 0, gpr::coord::at(x1, 0, 0) + translation_vec);
    gpr::coord::set(x2, 0, 1, gpr::coord::at(x1, 0, 1) + translation_vec);
    gpr::coord::set(x2, 0, 2, gpr::coord::at(x1, 0, 2) + translation_vec);

    AtomsConfiguration local_conf;
    setup_local_conf(local_conf, 3, {0, 1, 2});

    gpr::FieldMatrixd dist;
    distance.dist_rmsd(x1, x2, local_conf, dist);

    ASSERT_EQ(dist.rows(), 1);
    ASSERT_EQ(dist.cols(), 1);
    EXPECT_NEAR(dist(0, 0), 0.0, 1e-9);
}

TEST_F(DistanceTest, RmsdRotationalInvariance)
{
    gpr::Coord x1, x2;
    x1.resize(1, 3 * 3);
    x2.resize(1, 3 * 3);

    // Original configuration
    gpr::coord::set(x1, 0, 0, {1.0, 2.0, 3.0});
    gpr::coord::set(x1, 0, 1, {4.0, 5.0, 6.0});
    gpr::coord::set(x1, 0, 2, {7.0, 8.0, 9.0});

    // Rotated configuration (90 degrees around z-axis)
    // x' = -y, y' = x, z' = z
    gpr::coord::set(x2, 0, 0, {-2.0, 1.0, 3.0});
    gpr::coord::set(x2, 0, 1, {-5.0, 4.0, 6.0});
    gpr::coord::set(x2, 0, 2, {-8.0, 7.0, 9.0});

    double rmsd = calculate_aligned_rmsd(x1, x2);
    EXPECT_NEAR(rmsd, 0.0, 1e-9);
}

TEST_F(DistanceTest, RmsdKnownValue)
{
    gpr::Coord x1, x2;
    x1.resize(1, 3 * 2);
    x2.resize(1, 3 * 2);

    // Simple 2-atom system
    gpr::coord::set(x1, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(x1, 0, 1, {1.0, 0.0, 0.0});

    // Same system, but with the second atom moved
    gpr::coord::set(x2, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(x2, 0, 1, {1.0, 1.0, 0.0});

    // Expected RMSD calculation:
    // Centered x1: {-0.5, 0, 0}, {0.5, 0, 0}
    // Centered x2: {-0.5, -0.5, 0}, {0.5, 0.5, 0}
    // After optimal rotation (Kabsch), the deviation is known.
    // For this specific case, the aligned coordinates of x1 will be
    // rotated to match x2 as closely as possible. The resulting
    // RMSD should be sqrt(2 - sqrt(2)) / sqrt(2)...
    double expected_rmsd = 0.2071067811865475;

    double rmsd = calculate_aligned_rmsd(x1, x2);
    EXPECT_NEAR(rmsd, expected_rmsd, 1e-9);
}

namespace {

// Seven atoms with no symmetry, so the optimal rotation is unique.
Eigen::VectorXd asymmetricCluster()
{
    Eigen::VectorXd x(21);
    x << 0.0, 0.0, 0.0, 1.41, 0.12, -0.33, -0.57, 1.28, 0.44, 0.83, -0.91, 1.17,
        2.36, 0.88, 0.25, -1.62, -0.49, -0.71, 0.21, 2.43, -1.05;
    return x;
}

Eigen::VectorXd rigidlyMoved(const Eigen::VectorXd& x,
                             const Eigen::Matrix3d& rotation,
                             const Eigen::Vector3d& shift)
{
    Eigen::VectorXd y(x.size());
    for (Eigen::Index i = 0; i < x.size() / 3; ++i)
        y.segment<3>(3 * i) = rotation * x.segment<3>(3 * i) + shift;
    return y;
}

// Kabsch RMSD computed independently of the library: centre both clouds,
// take the SVD of the covariance and guard against a reflection.
double svdRmsd(const Eigen::VectorXd& reference, const Eigen::VectorXd& mobile)
{
    const Eigen::Index atoms = reference.size() / 3;
    const Eigen::Map<const Eigen::Matrix3Xd> r(reference.data(), 3, atoms);
    const Eigen::Map<const Eigen::Matrix3Xd> m(mobile.data(), 3, atoms);
    const Eigen::Matrix3Xd rc = r.colwise() - r.rowwise().mean();
    const Eigen::Matrix3Xd mc = m.colwise() - m.rowwise().mean();
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(
        mc * rc.transpose(), Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d d = Eigen::Matrix3d::Identity();
    d(2, 2) = (svd.matrixV() * svd.matrixU().transpose()).determinant() < 0.0
                  ? -1.0
                  : 1.0;
    const Eigen::Matrix3d rotation =
        svd.matrixV() * d * svd.matrixU().transpose();
    return std::sqrt((rotation * mc - rc).squaredNorm() /
                     static_cast<double>(atoms));
}

gpr::Coord asRow(const Eigen::VectorXd& x)
{
    gpr::Coord row(1, x.size());
    row.row(0) = x.transpose();
    return row;
}

}  // namespace

TEST_F(DistanceTest, KnownRigidMotionAlignsExactly)
{
    const Eigen::VectorXd reference = asymmetricCluster();
    const Eigen::Matrix3d rotation =
        Eigen::AngleAxisd(2.1, Eigen::Vector3d(0.3, -0.8, 0.52).normalized())
            .toRotationMatrix();
    const Eigen::VectorXd moved =
        rigidlyMoved(reference, rotation, Eigen::Vector3d(4.2, -7.5, 1.3));
    ASSERT_GT((moved - reference).norm(), 1.0);

    EXPECT_LT(calculate_aligned_rmsd(asRow(moved), asRow(reference)), 1e-12);
    EXPECT_LT(aux::rigidAlignedRmsd(reference, moved), 1e-12);
    // The aligned coordinates are the reference itself, atom by atom.
    const Eigen::VectorXd aligned =
        aux::kabschAlignProductToReactant(reference, moved);
    EXPECT_LT((aligned - reference).cwiseAbs().maxCoeff(), 1e-12);
}

TEST_F(DistanceTest, AlignedRmsdOfDistinctStructuresMatchesAnIndependentSvd)
{
    const Eigen::VectorXd reference = asymmetricCluster();
    Eigen::VectorXd distorted = reference;
    // A non-rigid change: two atoms move relative to the rest.
    distorted.segment<3>(6) += Eigen::Vector3d(0.31, -0.12, 0.4);
    distorted.segment<3>(15) += Eigen::Vector3d(-0.22, 0.5, 0.07);
    const Eigen::Matrix3d rotation =
        Eigen::AngleAxisd(-0.9, Eigen::Vector3d(1.0, 0.4, -0.2).normalized())
            .toRotationMatrix();
    distorted =
        rigidlyMoved(distorted, rotation, Eigen::Vector3d(-3.0, 2.0, 0.5));

    const double expected = svdRmsd(reference, distorted);
    ASSERT_GT(expected, 0.05);
    EXPECT_NEAR(aux::rigidAlignedRmsd(reference, distorted), expected,
                1e-12 * expected);
    EXPECT_NEAR(calculate_aligned_rmsd(asRow(distorted), asRow(reference)),
                expected, 1e-12 * expected);
    // The optimal superposition distance is symmetric in its arguments.
    EXPECT_NEAR(aux::rigidAlignedRmsd(distorted, reference), expected,
                1e-12 * expected);
}

TEST_F(DistanceTest, DistRmsdMultiConfig)
{
    // This test uses the main dist_rmsd function
    gpr::Coord x1, x2;
    gpr::FieldMatrixd dist;

    x1.resize(1, 3 * 3);  // One test configuration
    x2.resize(3, 3 * 3);  // Three reference configurations

    // Define the base configuration
    gpr::coord::set(x1, 0, 0, {1.0, 2.0, 3.0});
    gpr::coord::set(x1, 0, 1, {4.0, 5.0, 6.0});
    gpr::coord::set(x1, 0, 2, {7.0, 8.0, 9.0});

    // Config 1: A rotated version of x1 (should have RMSD ~ 0)
    gpr::coord::set(x2, 0, 0, {-2.0, 1.0, 3.0});
    gpr::coord::set(x2, 0, 1, {-5.0, 4.0, 6.0});
    gpr::coord::set(x2, 0, 2, {-8.0, 7.0, 9.0});

    // Config 2: A translated version of x1 (should have RMSD ~ 0)
    const Eigen::Vector3d T(1, 1, 1);
    gpr::coord::set(x2, 1, 0, gpr::coord::at(x1, 0, 0) + T);
    gpr::coord::set(x2, 1, 1, gpr::coord::at(x1, 0, 1) + T);
    gpr::coord::set(x2, 1, 2, gpr::coord::at(x1, 0, 2) + T);

    // Config 3: A distorted version (stretching one bond)
    gpr::coord::set(x2, 2, 0, {1.0, 2.0, 3.0});
    gpr::coord::set(x2, 2, 1,
                    {4.0, 5.0, 7.0});  // z coord changed from 6.0 to 7.0
    gpr::coord::set(x2, 2, 2, {7.0, 8.0, 9.0});
    // Expected RMSD for this case is sqrt( (1.0^2)/3 ) = 1/sqrt(3)
    double expected_rmsd_distorted = 0.4714045207910317;

    AtomsConfiguration local_conf;
    // NOTE(rg): This shouldn't be breaking with the conf_info.. but it does..
    // TBD
    setup_local_conf(local_conf, 3, {0, 1, 2});
    distance.dist_rmsd(x1, x2, local_conf, dist);

    ASSERT_EQ(dist.rows(), 1);
    ASSERT_EQ(dist.cols(), 3);
    EXPECT_NEAR(dist(0, 0), 0.0, 1e-9) << "Rotation failed";
    EXPECT_NEAR(dist(0, 1), 0.0, 1e-9) << "Translation failed";
    EXPECT_NEAR(dist(0, 2), expected_rmsd_distorted, 1e-9)
        << "Distortion failed";
}

TEST_F(DistanceTest, RmsdPermutationalInvariance)
{
    gpr::Coord x1, x2;
    x1.resize(1, 3 * 3);
    x2.resize(1, 3 * 3);
    gpr::FieldMatrixd dist;

    // A-B-A type molecule
    // Atom 0 (Type 0) at {0,0,0}
    // Atom 1 (Type 1) at {1,0,0}
    // Atom 2 (Type 0) at {1,1,0}
    gpr::coord::set(x1, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(x1, 0, 1, {1.0, 0.0, 0.0});
    gpr::coord::set(x1, 0, 2, {1.0, 1.0, 0.0});

    // Same molecule, but rotated 90 deg around Z and with atoms 0 and 2
    // permuted. Rotated positions: Atom 0 -> {0,0,0} Atom 1 -> {0,1,0} Atom 2
    // -> {-1,1,0} Permuted x2:
    gpr::coord::set(x2, 0, 0,
                    {-1.0, 1.0, 0.0});  // Original Atom 2's new position
    gpr::coord::set(x2, 0, 1,
                    {0.0, 1.0, 0.0});  // Original Atom 1's new position
    gpr::coord::set(x2, 0, 2,
                    {0.0, 0.0, 0.0});  // Original Atom 0's new position

    // Call the actual class method
    distance.dist_rmsd(x1, x2, conf_info, dist);

    ASSERT_EQ(dist.rows(), 1);
    ASSERT_EQ(dist.cols(), 1);
    EXPECT_NEAR(dist(0, 0), 0.0, 1e-9) << "RMSD failed to handle permutation";
}

TEST_F(DistanceTest, EmdIdentity)
{
    gpr::Coord x;
    x.resize(1, 3 * 3);
    gpr::coord::set(x, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(x, 0, 1, {1.5, 0.0, 0.0});
    gpr::coord::set(x, 0, 2, {0.0, 1.2, 0.5});

    AtomsConfiguration local_conf;
    setup_local_conf(local_conf, 3, {0, 1, 2});

    gpr::FieldMatrixd dist;
    distance.dist_emd(x, x, local_conf, dist);

    ASSERT_EQ(dist.rows(), 1);
    ASSERT_EQ(dist.cols(), 1);
    EXPECT_NEAR(dist(0, 0), 0.0, 1e-9);
}

TEST_F(DistanceTest, EmdSimpleTranslation)
{
    gpr::Coord x1, x2;
    x1.resize(1, 3 * 2);
    x2.resize(1, 3 * 2);

    gpr::coord::set(x1, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(x1, 0, 1, {1.0, 0.0, 0.0});

    const Eigen::Vector3d T(3.0, 4.0, 0.0);  // length = 5.0
    gpr::coord::set(x2, 0, 0, gpr::coord::at(x1, 0, 0) + T);
    gpr::coord::set(x2, 0, 1, gpr::coord::at(x1, 0, 1) + T);

    AtomsConfiguration local_conf;
    setup_local_conf(local_conf, 2, {0, 1});

    gpr::FieldMatrixd dist;
    distance.dist_emd(x1, x2, local_conf, dist);

    // EMD is the average sum of distances each atom travels.
    double expected_emd = 5.0;

    ASSERT_EQ(dist.rows(), 1);
    ASSERT_EQ(dist.cols(), 1);
    EXPECT_NEAR(dist(0, 0), expected_emd, 1e-9);
}

TEST_F(DistanceTest, EmdPermutationInvariance)
{
    gpr::Coord x1, x2;
    x1.resize(1, 3 * 3);
    x2.resize(1, 3 * 3);
    gpr::FieldMatrixd dist;

    // A-B-A type molecule, e.g. water
    // Atom 0 (Type 0) at {0,0,0}
    // Atom 1 (Type 1) at {1,0,0}
    // Atom 2 (Type 0) at {1,1,0}
    gpr::coord::set(x1, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(x1, 0, 1, {1.0, 0.0, 0.0});
    gpr::coord::set(x1, 0, 2, {1.0, 1.0, 0.0});

    // Same molecule, but with atoms 0 and 2 permuted in the list.
    // The EMD should be 0 because the Hungarian algorithm finds the
    // optimal zero-cost assignment for the identical atoms.
    gpr::coord::set(x2, 0, 0, {1.0, 1.0, 0.0});  // Original Atom 2's position
    gpr::coord::set(x2, 0, 1, {1.0, 0.0, 0.0});  // Original Atom 1's position
    gpr::coord::set(x2, 0, 2, {0.0, 0.0, 0.0});  // Original Atom 0's position

    AtomsConfiguration local_conf;
    setup_local_conf(local_conf, 3, {0, 1, 0});

    distance.dist_emd(x1, x2, local_conf, dist);

    ASSERT_EQ(dist.rows(), 1);
    ASSERT_EQ(dist.cols(), 1);
    EXPECT_NEAR(dist(0, 0), 0.0, 1e-9) << "EMD failed to handle permutation";
}

TEST_F(DistanceTest, EmdMultiTypeAndDistortion)
{
    gpr::Coord x1, x2;
    x1.resize(1, 4 * 3);
    x2.resize(1, 4 * 3);
    gpr::FieldMatrixd dist;

    // Two atoms of type 0, two of type 1
    gpr::coord::set(x1, 0, 0, {0.0, 0.0, 0.0});  // Type 0, idx 0
    gpr::coord::set(x1, 0, 1, {1.0, 0.0, 0.0});  // Type 0, idx 1
    gpr::coord::set(x1, 0, 2, {5.0, 0.0, 0.0});  // Type 1, idx 2
    gpr::coord::set(x1, 0, 3, {6.0, 0.0, 0.0});  // Type 1, idx 3

    // Distort one atom (idx 1 -> moved by 2.0)
    // and permute the type 1 atoms (idx 2 and 3)
    gpr::coord::set(x2, 0, 0, {0.0, 0.0, 0.0});  // Original pos of idx 0
    gpr::coord::set(x2, 0, 1,
                    {1.0, 2.0, 0.0});  // Original pos of idx 1 is moved
    gpr::coord::set(x2, 0, 2, {6.0, 0.0, 0.0});  // Original pos of idx 3
    gpr::coord::set(x2, 0, 3, {5.0, 0.0, 0.0});  // Original pos of idx 2

    AtomsConfiguration local_conf;
    setup_local_conf(local_conf, 4, {0, 0, 1, 1});

    distance.dist_emd(x1, x2, local_conf, dist);

    // The optimal assignment for type 0 will be (0->0, 1->1), cost = 2.0
    // The optimal assignment for type 1 will be (2->3, 3->2), cost = 0.0
    // Total EMD should be the sum of costs = 2.0
    // NOTE: Implementation is intensive (max of averages per type)
    // Type 0 avg = 2.0/2 = 1.0. Type 1 avg = 0.0. Max = 1.0.
    double expected_emd = 1.0;

    ASSERT_EQ(dist.rows(), 1);
    ASSERT_EQ(dist.cols(), 1);
    EXPECT_NEAR(dist(0, 0), expected_emd, 1e-9);
}

TEST_F(DistanceTest, EmdFailsRotationInvariance)
{
    gpr::Coord x1, x2;
    x1.resize(1, 3 * 2);
    x2.resize(1, 3 * 2);

    gpr::coord::set(x1, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(x1, 0, 1, {1.0, 0.0, 0.0});

    // Create a 90-degree rotation matrix around the Z-axis
    Eigen::Matrix3d R;
    R << cos(M_PI / 2), -sin(M_PI / 2), 0, sin(M_PI / 2), cos(M_PI / 2), 0, 0,
        0, 1;

    // Convert to Eigen::Vector3d to rotate
    Eigen::Vector3d p0 = gpr::coord::at(x1, 0, 0);
    Eigen::Vector3d p1 = gpr::coord::at(x1, 0, 1);

    Eigen::Vector3d p0_rot = R * p0;  // Stays at origin
    Eigen::Vector3d p1_rot = R * p1;  // Moves to {0, 1, 0}

    gpr::coord::set(x2, 0, 0, {p0_rot.x(), p0_rot.y(), p0_rot.z()});
    gpr::coord::set(x2, 0, 1, {p1_rot.x(), p1_rot.y(), p1_rot.z()});

    AtomsConfiguration local_conf;
    setup_local_conf(local_conf, 2, {0, 0});

    gpr::FieldMatrixd dist;
    distance.dist_emd(x1, x2, local_conf, dist);

    // An ideal rotation-invariant distance should be 0.
    // The current EMD will be non-zero.
    // Expected cost: dist(p0 to p0_rot) + dist(p1 to p1_rot) = 0 + sqrt((1-0)^2
    // + (0-1)^2) = sqrt(2). Intensive average = sqrt(2)/2 approx 0.707.
    EXPECT_NEAR(dist(0, 0), std::sqrt(2.0) / 2.0, 1e-9);
    EXPECT_FALSE(std::abs(dist(0, 0)) < 1e-9)
        << "Metric should NOT be rotation invariant";
}

TEST_F(DistanceTest, AssignmentDistinguishesCostsBelowOneNanounit)
{
    Eigen::MatrixXd costs(2, 2);
    costs << 0.0, 1e-12, 1e-12, 0.0;

    EXPECT_EQ(aux::solve_assignment_indices(costs), (std::vector<int>{0, 1}));
    EXPECT_EQ(aux::solve_assignment_problem(costs), 0.0);
}

TEST_F(DistanceTest, AssignmentMapsEachRowToItsColumn)
{
    Eigen::MatrixXd costs(3, 3);
    costs << 5, 1, 7, 8, 9, 2, 3, 7, 6;
    EXPECT_EQ(aux::solve_assignment_indices(costs),
              (std::vector<int>{1, 2, 0}));
    EXPECT_EQ(aux::solve_assignment_problem(costs), 6.0);

    const Eigen::MatrixXd rectangle = costs.leftCols(2);
    EXPECT_TRUE(aux::solve_assignment_indices(rectangle).empty());
    EXPECT_EQ(aux::solve_assignment_problem(rectangle),
              std::numeric_limits<double>::infinity());
    costs(1, 2) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(aux::solve_assignment_indices(costs).empty());
    EXPECT_EQ(aux::solve_assignment_problem(costs),
              std::numeric_limits<double>::infinity());
}

TEST_F(DistanceTest, AssignmentReturnsInfinityForNonfiniteCost)
{
    Eigen::MatrixXd cost_matrix(2, 2);
    cost_matrix << 0.0, 1.0, std::numeric_limits<double>::infinity(), 2.0;

    const double min_cost = aux::solve_assignment_problem(cost_matrix);

    EXPECT_TRUE(std::isinf(min_cost));
    EXPECT_GT(min_cost, 0.0);
}

TEST_F(DistanceTest, EmdReturnsInfinityForNonfiniteCoordinate)
{
    gpr::Coord x1, x2;
    x1.resize(1, 3 * 2);
    x2.resize(1, 3 * 2);

    gpr::coord::set(x1, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(x1, 0, 1, {1.0, 0.0, 0.0});
    gpr::coord::set(x2, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(x2, 0, 1,
                    {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0});

    AtomsConfiguration local_conf;
    setup_local_conf(local_conf, 2, {0, 0});

    gpr::FieldMatrixd dist;
    distance.dist_emd(x1, x2, local_conf, dist);

    ASSERT_EQ(dist.rows(), 1);
    ASSERT_EQ(dist.cols(), 1);
    EXPECT_TRUE(std::isinf(dist(0, 0)));
    EXPECT_GT(dist(0, 0), 0.0);
}

#ifdef USE_HIGHS
TEST_F(DistanceTest, AssignmentSolversGiveSameResult)
{
    Eigen::MatrixXd cost_matrix(4, 4);
    cost_matrix << 10, 19, 8, 15, 10, 18, 7, 17, 13, 16, 9, 14, 12, 19, 8, 18;
    double custom_solver_result = aux::solve_assignment_problem(cost_matrix);
    double highs_solver_result =
        aux::solve_assignment_problem_highs(cost_matrix);

    std::cout << "Custom solver result: " << custom_solver_result << '\n';
    std::cout << "HiGHS solver result:  " << highs_solver_result << '\n';

    EXPECT_NEAR(custom_solver_result, highs_solver_result, 1e-9)
        << "The custom solver and the HiGHS-based solver produced different "
           "minimum costs.";

    // See scripts/gen_constraint_test.py to verify
    EXPECT_NEAR(custom_solver_result, 49.0, 1e-9);
}
#endif  // USE_HIGHS

TEST_F(DistanceTest, CacheInverseDistances)
{
    gpr::Coord x1, x2;
    gpr::FieldMatrixd lengthscale, dist_direct, dist_cached;

    x1.resize(6, 2 * 3);
    x2.resize(6, 2 * 3);
    lengthscale.resize(1, 1);
    lengthscale(0, 0) = 1.0;

    // Reuse the DistAt test data
    gpr::coord::set(x1, 0, 0,
                    {8.982373164830571, 9.937230835772036, 7.894416323850492});
    gpr::coord::set(x1, 1, 0,
                    {8.978562773030582, 9.932116280672286, 7.898827614144257});
    gpr::coord::set(x1, 2, 0,
                    {8.976993347159784, 9.935874361177897, 7.894533919329630});
    gpr::coord::set(x1, 3, 0,
                    {8.982700234844764, 9.938213927286730, 7.892109355815186});
    gpr::coord::set(x1, 4, 0,
                    {8.989491283507103, 9.936555712126957, 7.892532513641982});
    gpr::coord::set(x1, 5, 0,
                    {8.983330780846810, 9.944154132051644, 7.875729042237787});
    gpr::coord::set(x1, 0, 1,
                    {7.652483227274959, 9.955905494573976, 7.877879589983660});
    gpr::coord::set(x1, 1, 1,
                    {7.648887496635559, 9.955170515128863, 7.872742150466696});
    gpr::coord::set(x1, 2, 1,
                    {7.644176926015588, 9.955573130196294, 7.878193601315998});
    gpr::coord::set(x1, 3, 1,
                    {7.643018372071518, 9.956281713287362, 7.875909963059283});
    gpr::coord::set(x1, 4, 1,
                    {7.645972793452610, 9.955825824010615, 7.876166184685688});
    gpr::coord::set(x1, 5, 1,
                    {7.650585914617185, 9.929441987442432, 7.882144032513800});
    x2 = x1;

    // Compute without cache
    distance.dist_at(x1, x2, conf_info, lengthscale, dist_direct);

    // Compute with cache
    distance.cacheInverseDistances(x1, x2, conf_info);
    ASSERT_TRUE(distance.hasCachedDistances());
    distance.dist_at_cached(x1, x2, conf_info, lengthscale, dist_cached);

    // Results should match
    ASSERT_EQ(dist_direct.rows(), dist_cached.rows());
    ASSERT_EQ(dist_direct.cols(), dist_cached.cols());
    for (Eigen::Index n = 0; n < dist_direct.rows(); ++n) {
        for (Eigen::Index m = 0; m < dist_direct.cols(); ++m) {
            EXPECT_NEAR(dist_direct(n, m), dist_cached(n, m), 1e-12)
                << "Cached distance mismatch at (" << n << ", " << m << ")";
        }
    }

    // Clear and verify
    distance.clearCache();
    ASSERT_FALSE(distance.hasCachedDistances());
}

TEST_F(DistanceTest, CachedSqMatchesSquaredDist)
{
    gpr::Coord x1, x2;
    gpr::FieldMatrixd lengthscale, dist_normal, dist_sq;

    x1.resize(3, 2 * 3);
    x2.resize(3, 2 * 3);
    lengthscale.resize(1, 1);
    lengthscale(0, 0) = 0.5;

    gpr::coord::set(x1, 0, 0, {8.982373, 9.937231, 7.894416});
    gpr::coord::set(x1, 1, 0, {8.978563, 9.932116, 7.898828});
    gpr::coord::set(x1, 2, 0, {8.976993, 9.935874, 7.894534});
    gpr::coord::set(x1, 0, 1, {7.652483, 9.955905, 7.877880});
    gpr::coord::set(x1, 1, 1, {7.648887, 9.955171, 7.872742});
    gpr::coord::set(x1, 2, 1, {7.644177, 9.955573, 7.878194});
    x2 = x1;

    // Cache and compute both variants
    distance.cacheInverseDistances(x1, x2, conf_info);
    distance.dist_at_cached(x1, x2, conf_info, lengthscale, dist_normal);
    distance.dist_at_cached_sq(x1, x2, conf_info, lengthscale, dist_sq);

    // dist_sq should equal dist_normal^2
    for (Eigen::Index n = 0; n < dist_normal.rows(); ++n) {
        for (Eigen::Index m = 0; m < dist_normal.cols(); ++m) {
            double expected_sq = dist_normal(n, m) * dist_normal(n, m);
            EXPECT_NEAR(dist_sq(n, m), expected_sq, 1e-12)
                << "Squared distance mismatch at (" << n << ", " << m << ")";
        }
    }
}

// A live cache must not answer for a geometry it was not built from. Row
// counts alone do not establish that: moving the atoms while keeping the shape
// leaves the cache "valid" by any count-based test, and the cached paths would
// then return distances for the previous positions with no diagnostic.
TEST_F(DistanceTest, CacheIsBypassedWhenCoordinatesChange)
{
    gpr::Coord x1, x2, x1_moved;
    gpr::FieldMatrixd lengthscale, cached, direct;

    x1.resize(3, 2 * 3);
    lengthscale.resize(1, 1);
    lengthscale(0, 0) = 0.5;

    gpr::coord::set(x1, 0, 0, {8.982373, 9.937231, 7.894416});
    gpr::coord::set(x1, 1, 0, {8.978563, 9.932116, 7.898828});
    gpr::coord::set(x1, 2, 0, {8.976993, 9.935874, 7.894534});
    gpr::coord::set(x1, 0, 1, {7.652483, 9.955905, 7.877880});
    gpr::coord::set(x1, 1, 1, {7.648887, 9.955171, 7.872742});
    gpr::coord::set(x1, 2, 1, {7.644177, 9.955573, 7.878194});
    x2 = x1;

    distance.cacheInverseDistances(x1, x2, conf_info);
    ASSERT_TRUE(distance.hasCachedDistances());

    // Same shape, different positions: displace one atom in one configuration.
    x1_moved = x1;
    gpr::coord::set(x1_moved, 0, 0, {8.482373, 9.437231, 7.394416});

    distance.dist_at_cached(x1_moved, x2, conf_info, lengthscale, cached);

    // The uncached routine is the reference for this geometry.
    aux::Distance fresh;
    fresh.dist_at(x1_moved, x2, conf_info, lengthscale, direct);

    ASSERT_EQ(cached.rows(), direct.rows());
    ASSERT_EQ(cached.cols(), direct.cols());
    for (Eigen::Index n = 0; n < direct.rows(); ++n) {
        for (Eigen::Index m = 0; m < direct.cols(); ++m) {
            EXPECT_DOUBLE_EQ(cached(n, m), direct(n, m))
                << "stale cache answered for the moved geometry at (" << n
                << ", " << m << ")";
        }
    }
}

TEST_F(DistanceTest, CacheWithDifferentLengthscales)
{
    gpr::Coord x1, x2;
    gpr::FieldMatrixd ls1, ls2, dist1_cached, dist2_cached, dist1_direct,
        dist2_direct;

    x1.resize(3, 2 * 3);
    x2.resize(3, 2 * 3);

    gpr::coord::set(x1, 0, 0, {8.982, 9.937, 7.894});
    gpr::coord::set(x1, 1, 0, {8.979, 9.932, 7.899});
    gpr::coord::set(x1, 2, 0, {8.977, 9.936, 7.895});
    gpr::coord::set(x1, 0, 1, {7.652, 9.956, 7.878});
    gpr::coord::set(x1, 1, 1, {7.649, 9.955, 7.873});
    gpr::coord::set(x1, 2, 1, {7.644, 9.956, 7.878});
    x2 = x1;

    ls1.resize(1, 1);
    ls1(0, 0) = 1.0;
    ls2.resize(1, 1);
    ls2(0, 0) = 0.3;

    // Cache once, use with two different lengthscales
    distance.cacheInverseDistances(x1, x2, conf_info);

    distance.dist_at_cached(x1, x2, conf_info, ls1, dist1_cached);
    distance.dist_at_cached(x1, x2, conf_info, ls2, dist2_cached);

    // Compare against direct computation
    aux::Distance direct;
    direct.dist_at(x1, x2, conf_info, ls1, dist1_direct);
    direct.dist_at(x1, x2, conf_info, ls2, dist2_direct);

    for (Eigen::Index n = 0; n < dist1_cached.rows(); ++n) {
        for (Eigen::Index m = 0; m < dist1_cached.cols(); ++m) {
            EXPECT_NEAR(dist1_cached(n, m), dist1_direct(n, m), 1e-12)
                << "ls=1.0 mismatch at (" << n << ", " << m << ")";
            EXPECT_NEAR(dist2_cached(n, m), dist2_direct(n, m), 1e-12)
                << "ls=0.3 mismatch at (" << n << ", " << m << ")";
        }
    }
}

// =============================================================================
// Space-Filling Curve Tests
// =============================================================================

#include "../../../gpr/auxiliary/SpaceFilling.h"

TEST(SpaceFillingTest, MortonBasic)
{
    // Morton index interleaves bits: xyz -> ...z2y2x2z1y1x1z0y0x0
    // For single-bit inputs: morton(1,0,0) = 001 = 1
    //                        morton(0,1,0) = 010 = 2
    //                        morton(0,0,1) = 100 = 4
    EXPECT_EQ(gpr::sfc::morton_3d(1, 0, 0), 1u);
    EXPECT_EQ(gpr::sfc::morton_3d(0, 1, 0), 2u);
    EXPECT_EQ(gpr::sfc::morton_3d(0, 0, 1), 4u);
    EXPECT_EQ(gpr::sfc::morton_3d(1, 1, 1), 7u);

    // Two-bit inputs: morton(2,0,0) = 001000 = 8
    EXPECT_EQ(gpr::sfc::morton_3d(2, 0, 0), 8u);
    EXPECT_EQ(gpr::sfc::morton_3d(3, 3, 3), 63u);  // 111111 in binary
}

TEST(SpaceFillingTest, MortonToHilbert)
{
    // Test that Morton->Hilbert conversion produces valid output
    // Hilbert indices should be unique for unique Morton indices
    std::set<uint32_t> hilbert_set;
    for (uint32_t m = 0; m < 64; ++m) {  // 2^6 = 64 for 2 bits per dim
        uint32_t h = gpr::sfc::morton_to_hilbert_3d(m, 2);
        EXPECT_LT(h, 64u) << "Hilbert index out of range for morton=" << m;
        hilbert_set.insert(h);
    }
    // All 64 values should be unique (bijection)
    EXPECT_EQ(hilbert_set.size(), 64u);
}

TEST(SpaceFillingTest, HilbertLocalityProperty)
{
    // Hilbert curves preserve locality: all 8 corners of a cube should produce
    // unique, valid Hilbert indices
    std::vector<std::tuple<double, double, double>> corners = {
        {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
        {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}};

    std::set<uint32_t> hilbert_set;
    for (const auto& [x, y, z]: corners) {
        uint32_t h = gpr::sfc::hilbert_3d(x, y, z, 0.0, 1.0, 4);
        // 4 bits per dim = 4096 possible values
        EXPECT_LT(h, 4096u) << "Hilbert index out of range";
        hilbert_set.insert(h);
    }

    // All 8 corners should map to distinct Hilbert indices
    EXPECT_EQ(hilbert_set.size(), 8u);
}

TEST(SpaceFillingTest, HilbertPermutation)
{
    // Test permutation generation for a simple 4-atom system
    // Place atoms at corners of a tetrahedron
    std::vector<double> coords = {
        0.0, 0.0,  0.0,  // atom 0: origin
        1.0, 0.0,  0.0,  // atom 1: along x
        0.5, 0.87, 0.0,  // atom 2: in xy plane
        0.5, 0.29, 0.82  // atom 3: above plane
    };

    auto perm = gpr::sfc::hilbert_permutation(coords.data(), 4, 8);

    ASSERT_EQ(perm.size(), 4u);

    // Check that permutation is valid (contains 0,1,2,3 exactly once)
    std::vector<size_t> sorted_perm = perm;
    std::sort(sorted_perm.begin(), sorted_perm.end());
    EXPECT_EQ(sorted_perm, (std::vector<size_t>{0, 1, 2, 3}));
}

TEST(SpaceFillingTest, HilbertPermutationEmpty)
{
    auto perm = gpr::sfc::hilbert_permutation(nullptr, 0, 8);
    EXPECT_TRUE(perm.empty());
}

TEST(SpaceFillingTest, HilbertPermutationSingleAtom)
{
    std::vector<double> coords = {1.0, 2.0, 3.0};
    auto perm = gpr::sfc::hilbert_permutation(coords.data(), 1, 8);
    ASSERT_EQ(perm.size(), 1u);
    EXPECT_EQ(perm[0], 0u);
}

TEST_F(DistanceTest, EmdLocalNormEquivalenceAndHomogeneity)
{
    // p0fy: dist_emd returns max_t (1/n_t) OptAssign_t with a Euclidean ground
    // distance. In the identity-assignment regime (steps below the swap radius)
    // a single atom type gives EMD = (1/n) sum_i ||s_i||, which is locally
    // norm-equivalent to the Cartesian step ||s|| with c1 = 1/n, c2 =
    // 1/sqrt(n). Symbolic proof: scripts/derive_emd_trust_norm_equivalence.py.
    const int n = 4;
    const double base[4][3] = {
        {0.0, 0.0, 0.0}, {3.0, 0.0, 0.0}, {0.0, 3.0, 0.0}, {0.0, 0.0, 3.0}};
    const double sd[4][3] = {{0.05, -0.03, 0.02},
                             {-0.04, 0.06, 0.01},
                             {0.02, 0.05, -0.03},
                             {-0.01, 0.02, 0.07}};
    ::gpr::Coord x1, x2, x2b;
    x1.resize(1, 3 * n);
    x2.resize(1, 3 * n);
    x2b.resize(1, 3 * n);
    double snorm2 = 0.0;
    double sum_atom_norm = 0.0;
    for (int i = 0; i < n; ++i) {
        ::gpr::coord::set(x1, 0, i, {base[i][0], base[i][1], base[i][2]});
        ::gpr::coord::set(x2, 0, i,
                          {base[i][0] + sd[i][0], base[i][1] + sd[i][1],
                           base[i][2] + sd[i][2]});
        ::gpr::coord::set(
            x2b, 0, i,
            {base[i][0] + 2.0 * sd[i][0], base[i][1] + 2.0 * sd[i][1],
             base[i][2] + 2.0 * sd[i][2]});
        const double a2 =
            sd[i][0] * sd[i][0] + sd[i][1] * sd[i][1] + sd[i][2] * sd[i][2];
        snorm2 += a2;
        sum_atom_norm += std::sqrt(a2);
    }
    const double snorm = std::sqrt(snorm2);

    ::gpr::AtomsConfiguration conf;
    conf.atoms_mov.type.resize(1, n);
    for (int i = 0; i < n; ++i)
        conf.atoms_mov.type(0, i) = 0;  // single type

    ::gpr::FieldMatrixd d_self, d1, d1r, d2;
    distance.dist_emd(x1, x1, conf, d_self);
    distance.dist_emd(x1, x2, conf, d1);
    distance.dist_emd(x2, x1, conf, d1r);
    distance.dist_emd(x1, x2b, conf, d2);
    const double emd = d1(0, 0);

    EXPECT_NEAR(d_self(0, 0), 0.0, 1e-12);      // identity of indiscernibles
    EXPECT_NEAR(emd, d1r(0, 0), 1e-12);         // symmetry
    EXPECT_NEAR(emd, sum_atom_norm / n, 1e-9);  // identity-regime value
    const double c1 = 1.0 / n;
    const double c2 = 1.0 / std::sqrt(static_cast<double>(n));
    EXPECT_GE(emd, c1 * snorm - 1e-9);       // lower norm-equivalence
    EXPECT_LE(emd, c2 * snorm + 1e-9);       // upper norm-equivalence
    EXPECT_NEAR(d2(0, 0), 2.0 * emd, 1e-9);  // positive homogeneity
}

TEST_F(DistanceTest, CubicCellPairAtHalfPlusEpsWraps)
{
    const double L = 10.0;
    const double eps = 0.1;
    AtomsConfiguration conf;
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type.setZero();
    conf.pairtype.resize(1, 1);
    conf.pairtype.setZero();
    conf.n_pt = 1;
    conf.cell[0] = L;
    conf.cell[4] = L;
    conf.cell[8] = L;

    Coord wrapped(1, 6);
    wrapped << 0.0, 0.0, 0.0, L / 2.0 + eps, 0.0, 0.0;
    Coord short_pair(1, 6);
    short_pair << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;

    FieldMatrixd lengthscale(1, 1);
    lengthscale.setConstant(1.0);
    FieldMatrixd dist;
    distance.dist_at(short_pair, wrapped, conf, lengthscale, dist);

    const double inv_short = 1.0;
    const double inv_wrapped = 1.0 / (L / 2.0 - eps);
    const double inv_cartesian = 1.0 / (L / 2.0 + eps);
    const double expected =
        std::sqrt(2.0 * (inv_short - inv_wrapped) * (inv_short - inv_wrapped));
    const double cartesian = std::sqrt(2.0 * (inv_short - inv_cartesian) *
                                       (inv_short - inv_cartesian));
    EXPECT_NEAR(dist(0, 0), expected, 1.0e-12);
    EXPECT_GT(std::abs(dist(0, 0) - cartesian), 1.0e-6);
}

TEST_F(DistanceTest, CubicCellAcrossAndImagePairsMatch)
{
    const double L = 10.0;
    AtomsConfiguration conf;
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type.setZero();
    conf.pairtype.resize(1, 1);
    conf.pairtype.setZero();
    conf.n_pt = 1;
    conf.cell[0] = L;
    conf.cell[4] = L;
    conf.cell[8] = L;

    Coord across(1, 6);
    across << 0.0, 0.0, 0.0, L / 2.0 + 0.1, 0.0, 0.0;
    Coord image(1, 6);
    image << 0.0, 0.0, 0.0, L / 2.0 - 0.1, 0.0, 0.0;

    FieldMatrixd lengthscale(1, 1);
    lengthscale.setConstant(1.0);
    FieldMatrixd wrapped;
    distance.dist_at(across, image, conf, lengthscale, wrapped, true);
    ASSERT_EQ(wrapped.rows(), 1);
    ASSERT_EQ(wrapped.cols(), 1);
    EXPECT_NEAR(wrapped(0, 0), 0.0, 1e-12);

    AtomsConfiguration isolated = conf;
    for (double& v: isolated.cell)
        v = 0.0;
    FieldMatrixd cartesian;
    distance.dist_at(across, image, isolated, lengthscale, cartesian, true);
    const double inv_across = 1.0 / (L / 2.0 + 0.1);
    const double inv_image = 1.0 / (L / 2.0 - 0.1);
    const double inv_diff = inv_across - inv_image;
    EXPECT_NEAR(cartesian(0, 0), std::sqrt(2.0 * inv_diff * inv_diff), 1e-12);
    EXPECT_GT(cartesian(0, 0), wrapped(0, 0));
}

TEST_F(DistanceTest, ZeroCellInverseDistanceMatchesCartesian)
{
    AtomsConfiguration conf;
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type.setZero();
    conf.pairtype.resize(1, 1);
    conf.pairtype.setZero();
    conf.n_pt = 1;

    Coord x(1, 6);
    x << 0.0, 0.0, 0.0, 1.25, 0.0, 0.0;
    FieldMatrixd lengthscale(1, 1);
    lengthscale.setConstant(1.0);
    FieldMatrixd dist;
    distance.dist_at(x, x, conf, lengthscale, dist);
    EXPECT_EQ(dist(0, 0), 0.0);
}

// A warm inverse-distance cache is keyed by the geometry that produced the
// stored 1/r values. Moving coordinates and the cell are not that whole
// geometry: moving-frozen pairs read frozen positions, and the pair index
// reads atom types and the pair-type map. The reference is a Distance that
// never cached, on a triclinic cell.
::gpr::AtomsConfiguration triclinicMovingFrozen()
{
    ::gpr::AtomsConfiguration conf;
    const double cell[9] = {5.0, 0.0, 0.0, 1.0, 6.0, 0.0, 0.2, 0.3, 7.0};
    for (int i = 0; i < 9; ++i)
        conf.cell[i] = cell[i];
    conf.atoms_mov.resize(1);
    conf.atoms_mov.type(0, 0) = 0;
    conf.atoms_froz_active.resize(1);
    conf.atoms_froz_active.type(0, 0) = 1;
    // Near the +a face so the minimum image is the periodic one, not the
    // Cartesian vector. A later stretch of a changes that image.
    conf.atoms_froz_active.positions(0, 0) = 4.2;
    conf.atoms_froz_active.positions(0, 1) = 0.15;
    conf.atoms_froz_active.positions(0, 2) = 0.05;
    conf.pairtype.resize(2, 2);
    conf.pairtype.setConstant(EMPTY);
    conf.pairtype(0, 0) = 0;
    conf.pairtype(0, 1) = 1;
    conf.pairtype(1, 0) = 1;
    conf.n_pt = 2;
    return conf;
}

::gpr::Coord twoMovingRows()
{
    ::gpr::Coord x(2, 3);
    x.row(0) << 0.0, 0.0, 0.0;
    x.row(1) << 0.35, 0.08, 0.12;
    return x;
}

::gpr::FieldMatrixd unequalLengthScales()
{
    ::gpr::FieldMatrixd lengthscale(1, 2);
    lengthscale(0, 0) = 1.0;
    lengthscale(0, 1) = 0.25;
    return lengthscale;
}

void expectCachedAgrees(aux::Distance& cached_calc, const ::gpr::Coord& x,
                        const ::gpr::AtomsConfiguration& conf,
                        const ::gpr::FieldMatrixd& lengthscale,
                        const char* label, double tol)
{
    ::gpr::FieldMatrixd cached, direct, cached_sq, direct_sq;
    cached_calc.dist_at_cached(x, x, conf, lengthscale, cached);
    cached_calc.dist_at_cached_sq(x, x, conf, lengthscale, cached_sq);
    aux::Distance fresh;
    fresh.dist_at(x, x, conf, lengthscale, direct);
    fresh.dist_at(x, x, conf, lengthscale, direct_sq, false);
    ASSERT_EQ(cached.rows(), direct.rows()) << label;
    ASSERT_EQ(cached.cols(), direct.cols()) << label;
    ASSERT_EQ(cached_sq.rows(), direct_sq.rows()) << label;
    ASSERT_EQ(cached_sq.cols(), direct_sq.cols()) << label;
    for (Eigen::Index n = 0; n < direct.rows(); ++n) {
        for (Eigen::Index m = 0; m < direct.cols(); ++m) {
            EXPECT_NEAR(cached(n, m), direct(n, m), tol)
                << label << " distance at (" << n << ", " << m << ")";
            EXPECT_NEAR(cached_sq(n, m), direct_sq(n, m), tol)
                << label << " squared distance at (" << n << ", " << m << ")";
        }
    }
}

TEST_F(DistanceTest, CacheIsBypassedWhenFrozenGeometryChanges)
{
    const ::gpr::Coord x = twoMovingRows();
    const ::gpr::FieldMatrixd lengthscale = unequalLengthScales();
    const ::gpr::AtomsConfiguration original = triclinicMovingFrozen();

    distance.cacheInverseDistances(x, x, original);
    ASSERT_TRUE(distance.hasCachedDistances());

    ::gpr::FieldMatrixd original_direct;
    aux::Distance reference;
    reference.dist_at(x, x, original, lengthscale, original_direct);

    ::gpr::AtomsConfiguration moved = original;
    moved.atoms_froz_active.positions(0, 0) = 1.2;
    moved.atoms_froz_active.positions(0, 1) = 0.4;
    moved.atoms_froz_active.positions(0, 2) = 0.2;
    ::gpr::FieldMatrixd moved_direct;
    reference.dist_at(x, x, moved, lengthscale, moved_direct);
    ASSERT_GT((original_direct - moved_direct).cwiseAbs().maxCoeff(), 1e-6)
        << "moving the frozen atom did not change the reference distance";
    expectCachedAgrees(distance, x, moved, lengthscale, "moved frozen atom",
                       0.0);

    ::gpr::AtomsConfiguration masked = original;
    masked.atoms_froz_active.clear();
    ::gpr::FieldMatrixd masked_direct;
    reference.dist_at(x, x, masked, lengthscale, masked_direct);
    ASSERT_GT((original_direct - masked_direct).cwiseAbs().maxCoeff(), 1e-6)
        << "dropping the frozen atom did not change the reference distance";
    expectCachedAgrees(distance, x, masked, lengthscale,
                       "frozen atom left the active set", 0.0);

    ::gpr::AtomsConfiguration retyped = original;
    retyped.atoms_froz_active.type(0, 0) = 0;
    ::gpr::FieldMatrixd retyped_direct;
    reference.dist_at(x, x, retyped, lengthscale, retyped_direct);
    ASSERT_GT((original_direct - retyped_direct).cwiseAbs().maxCoeff(), 1e-6)
        << "changing the frozen type did not change the reference distance";
    expectCachedAgrees(distance, x, retyped, lengthscale,
                       "frozen atom type changed", 0.0);

    ::gpr::AtomsConfiguration deactivated = original;
    deactivated.pairtype(0, 1) = EMPTY;
    deactivated.pairtype(1, 0) = EMPTY;
    ::gpr::FieldMatrixd deactivated_direct;
    reference.dist_at(x, x, deactivated, lengthscale, deactivated_direct);
    ASSERT_GT((original_direct - deactivated_direct).cwiseAbs().maxCoeff(),
              1e-6)
        << "deactivating the pair type did not change the reference distance";
    expectCachedAgrees(distance, x, deactivated, lengthscale,
                       "moving-frozen pair type deactivated", 0.0);

    ::gpr::AtomsConfiguration stretched = original;
    stretched.cell[0] = 20.0;
    ::gpr::FieldMatrixd stretched_direct;
    reference.dist_at(x, x, stretched, lengthscale, stretched_direct);
    ASSERT_GT((original_direct - stretched_direct).cwiseAbs().maxCoeff(), 1e-6)
        << "stretching the triclinic cell did not change the reference "
           "distance";
    expectCachedAgrees(distance, x, stretched, lengthscale,
                       "changed triclinic cell", 0.0);

    // The cache still describes the geometry it was built from.
    expectCachedAgrees(distance, x, original, lengthscale, "original geometry",
                       1e-12);

    // Moving-atom types select the pair index. A frozen-type check does not
    // cover that half of the key.
    aux::Distance moving_types;
    moving_types.cacheInverseDistances(x, x, original);
    ::gpr::AtomsConfiguration moving_retyped = original;
    moving_retyped.atoms_mov.type(0, 0) = 1;
    ::gpr::FieldMatrixd moving_direct;
    reference.dist_at(x, x, moving_retyped, lengthscale, moving_direct);
    ASSERT_GT((original_direct - moving_direct).cwiseAbs().maxCoeff(), 1e-6)
        << "changing the moving atom type did not change the reference "
           "distance";
    expectCachedAgrees(moving_types, x, moving_retyped, lengthscale,
                       "moving atom type changed", 0.0);

    // The cache is filled against n_pt, while an ARD lengthscale wider than
    // that count still admits the higher pair index on the direct path.
    // Raising the count must miss a cache that never stored that pair.
    aux::Distance pair_count;
    ::gpr::AtomsConfiguration narrowed = original;
    narrowed.n_pt = 1;
    pair_count.cacheInverseDistances(x, x, narrowed);
    ASSERT_TRUE(pair_count.hasCachedDistances());
    expectCachedAgrees(pair_count, x, original, lengthscale,
                       "active pair-type count raised", 0.0);
}

TEST_F(DistanceTest, EmdCubicCellWrapsHalfPlusEpsToImage)
{
    const double L = 10.0;
    const double eps = 0.1;

    AtomsConfiguration periodic_conf;
    setup_local_conf(periodic_conf, 2, {0, 0});
    periodic_conf.cell[0] = L;
    periodic_conf.cell[4] = L;
    periodic_conf.cell[8] = L;

    AtomsConfiguration zero_conf;
    setup_local_conf(zero_conf, 2, {0, 0});

    Coord ref(1, 6);
    ref << 0.0, 0.0, 0.0, 2.0, 0.0, 0.0;
    Coord across(1, 6);
    across << 0.0, 0.0, 0.0, 2.0 + L / 2.0 + eps, 0.0, 0.0;
    Coord image(1, 6);
    image << 0.0, 0.0, 0.0, 2.0 + L / 2.0 - eps, 0.0, 0.0;

    FieldMatrixd emd_across_pbc, emd_image_pbc;
    distance.dist_emd(ref, across, periodic_conf, emd_across_pbc);
    distance.dist_emd(ref, image, periodic_conf, emd_image_pbc);
    ASSERT_EQ(emd_across_pbc.rows(), 1);
    ASSERT_EQ(emd_across_pbc.cols(), 1);
    EXPECT_NEAR(emd_across_pbc(0, 0), emd_image_pbc(0, 0), 1.0e-12);
    EXPECT_NEAR(emd_across_pbc(0, 0), (L / 2.0 - eps) / 2.0, 1.0e-12);

    // Zero cell stays byte-identical to Cartesian assignment costs.
    FieldMatrixd emd_across_zero;
    distance.dist_emd(ref, across, zero_conf, emd_across_zero);
    EXPECT_DOUBLE_EQ(emd_across_zero(0, 0), (L / 2.0 + eps) / 2.0);
    EXPECT_GT(emd_across_zero(0, 0), emd_across_pbc(0, 0));

    // Non-finite coordinates in a periodic cell still saturate to +inf.
    Coord nonfinite = across;
    nonfinite(0, 3) = std::numeric_limits<double>::quiet_NaN();
    FieldMatrixd emd_nonfinite;
    distance.dist_emd(ref, nonfinite, periodic_conf, emd_nonfinite);
    EXPECT_TRUE(std::isinf(emd_nonfinite(0, 0)));
    EXPECT_GT(emd_nonfinite(0, 0), 0.0);
}

TEST_F(DistanceTest, CacheInverseDistancesGuardsCoincidentAndMicSelfPairs)
{
    AtomsConfiguration conf;
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type.setZero();
    conf.pairtype.resize(1, 1);
    conf.pairtype.setZero();
    conf.n_pt = 1;

    FieldMatrixd lengthscale(1, 1);
    lengthscale.setConstant(1.5);

    // Two coincident moving atoms in row 0, normal pair in row 1.
    Coord coords(2, 6);
    coords << 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0;

    FieldMatrixd dist_direct, dist_cached, dist_cached_sq;
    distance.dist_at(coords, coords, conf, lengthscale, dist_direct);
    distance.cacheInverseDistances(coords, coords, conf);
    distance.dist_at_cached(coords, coords, conf, lengthscale, dist_cached);
    distance.dist_at_cached_sq(coords, coords, conf, lengthscale,
                               dist_cached_sq);

    for (Eigen::Index r = 0; r < 2; ++r) {
        for (Eigen::Index c = 0; c < 2; ++c) {
            EXPECT_TRUE(std::isfinite(dist_direct(r, c)))
                << "direct (" << r << "," << c << ")";
            EXPECT_TRUE(std::isfinite(dist_cached(r, c)))
                << "cached (" << r << "," << c << ")";
            EXPECT_TRUE(std::isfinite(dist_cached_sq(r, c)))
                << "cached_sq (" << r << "," << c << ")";
            EXPECT_DOUBLE_EQ(dist_cached(r, c), dist_direct(r, c));
        }
    }
    EXPECT_DOUBLE_EQ(dist_cached(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(dist_cached(1, 1), 0.0);
    EXPECT_GT(dist_cached(0, 1), 0.0);

    // Pair that MIC-wraps onto itself (separation L along x in cubic cell L).
    const double L = 10.0;
    AtomsConfiguration pbc_conf = conf;
    pbc_conf.cell[0] = L;
    pbc_conf.cell[4] = L;
    pbc_conf.cell[8] = L;

    Coord mic_self(2, 6);
    mic_self << 0.0, 0.0, 0.0, L, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0;

    FieldMatrixd pbc_direct, pbc_cached;
    distance.dist_at(mic_self, mic_self, pbc_conf, lengthscale, pbc_direct);
    distance.cacheInverseDistances(mic_self, mic_self, pbc_conf);
    distance.dist_at_cached(mic_self, mic_self, pbc_conf, lengthscale,
                            pbc_cached);
    for (Eigen::Index r = 0; r < 2; ++r) {
        for (Eigen::Index c = 0; c < 2; ++c) {
            EXPECT_TRUE(std::isfinite(pbc_direct(r, c)));
            EXPECT_TRUE(std::isfinite(pbc_cached(r, c)));
            EXPECT_DOUBLE_EQ(pbc_cached(r, c), pbc_direct(r, c));
            EXPECT_DOUBLE_EQ(pbc_cached(r, c), dist_cached(r, c));
        }
    }

    // Moving atom coincident with an active frozen atom (including MIC-self)
    // and batch size >= 16 to exercise the Highway recip_sqrt_inplace path.
    AtomsConfiguration froz_conf = pbc_conf;
    froz_conf.atoms_mov.type.resize(1, 1);
    froz_conf.atoms_mov.type.setZero();
    froz_conf.atoms_froz_active.type.resize(1, 1);
    froz_conf.atoms_froz_active.type.setZero();
    froz_conf.atoms_froz_active.positions.resize(1, 3);
    froz_conf.atoms_froz_active.positions << 0.0, 0.0, 0.0;

    constexpr Eigen::Index kBatch = 20;
    Coord batch(kBatch, 3);
    batch.setZero();
    batch(0, 0) = 0.0;  // exact coincident with frozen atom
    batch(1, 0) = L;    // MIC-self coincident with frozen atom
    for (Eigen::Index row = 2; row < kBatch; ++row) {
        batch(row, 0) = 0.5 + 0.1 * static_cast<double>(row);
    }

    FieldMatrixd froz_direct, froz_cached;
    distance.dist_at(batch, batch, froz_conf, lengthscale, froz_direct);
    distance.cacheInverseDistances(batch, batch, froz_conf);
    distance.dist_at_cached(batch, batch, froz_conf, lengthscale, froz_cached);
    for (Eigen::Index r = 0; r < kBatch; ++r) {
        for (Eigen::Index c = 0; c < kBatch; ++c) {
            EXPECT_TRUE(std::isfinite(froz_direct(r, c)));
            EXPECT_TRUE(std::isfinite(froz_cached(r, c)));
            EXPECT_DOUBLE_EQ(froz_cached(r, c), froz_direct(r, c));
        }
    }
    EXPECT_DOUBLE_EQ(froz_cached(0, 1), 0.0);
}

} /* namespace tests */
} /* namespace gpr */
