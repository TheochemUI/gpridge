/*
 * GradientTest.cpp
 *
 *  Created on: 23 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "GradientTest.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "../../../gpr/Enums.h"
#include "../../../gpr/auxiliary/Distance.h"

namespace gpr {
namespace tests {

GradientTest::GradientTest()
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

GradientTest::~GradientTest() { }

TEST(GradientExactnessTest, MovingPairtypeDerivativeMatchesScalarFormula)
{
    aux::Gradient gradient;
    gpr::AtomsConfiguration conf;
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type.setConstant(0);
    conf.atoms_froz_active.type.resize(1, 0);
    conf.atoms_froz_active.positions.resize(1, 0);
    conf.pairtype.resize(2, 2);
    conf.pairtype(0, 0) = 0;
    conf.pairtype(0, 1) = 1;
    conf.pairtype(1, 0) = 1;
    conf.pairtype(1, 1) = EMPTY;
    conf.n_pt = 2;

    constexpr Eigen::Index n1 = 3;
    constexpr Eigen::Index n2 = 13;
    gpr::Coord x1(n1, 6);
    gpr::Coord x2(n2, 6);
    for (Eigen::Index row = 0; row < n1; ++row) {
        const double t = 0.17 * static_cast<double>(row + 1);
        x1(row, 0) = 0.31 + t;
        x1(row, 1) = -0.42 + 0.5 * t;
        x1(row, 2) = 0.73 - 0.25 * t;
        x1(row, 3) = 118.0 / 100.0 - 0.3 * t;
        x1(row, 4) = 0.22 + 0.7 * t;
        x1(row, 5) = -0.57 + 0.4 * t;
    }
    for (Eigen::Index row = 0; row < n2; ++row) {
        const double t = 0.09 * static_cast<double>(row + 1);
        x2(row, 0) = -0.15 + 0.8 * t;
        x2(row, 1) = 0.48 - 0.2 * t;
        x2(row, 2) = -0.33 + 0.6 * t;
        x2(row, 3) = 0.91 + 0.1 * t;
        x2(row, 4) = -0.26 + 0.9 * t;
        x2(row, 5) = 0.64 - 0.35 * t;
    }

    gpr::FieldMatrixIdx dims(1, 1);
    dims(0, 0) = 1;
    gpr::FieldMatrixd length_scale(1, 1);
    length_scale(0, 0) = 0.83;

    gpr::Derivatives<std::vector<gpr::FieldMatrixd>> derivatives;
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>> derivatives_pt;
    const uint8_t calc_options =
        OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
        OptionsForGradCalculation::D12 | OptionsForGradCalculation::D1_pt |
        OptionsForGradCalculation::D2_pt | OptionsForGradCalculation::D12_pt;

    gradient.calculateDerivativesSameDim(x1, x2, conf, length_scale, dims,
                                         calc_options, derivatives,
                                         derivatives_pt);

    ASSERT_EQ(derivatives.D1.size(), 1);
    ASSERT_EQ(derivatives.D2.size(), 1);
    ASSERT_EQ(derivatives.D12.size(), 1);
    ASSERT_EQ(derivatives_pt.D1.size(), 2);
    ASSERT_EQ(derivatives_pt.D2.size(), 2);
    ASSERT_EQ(derivatives_pt.D12.size(), 2);

    gpr::FieldMatrixd d1_ref = gpr::FieldMatrixd::Zero(n1, n2);
    gpr::FieldMatrixd d2_ref = gpr::FieldMatrixd::Zero(n1, n2);
    gpr::FieldMatrixd d12_ref = gpr::FieldMatrixd::Zero(n1, n2);
    const double l2rec = 1.0 / (length_scale(0, 0) * length_scale(0, 0));
    for (Eigen::Index n = 0; n < n1; ++n) {
        const double x1dx = x1(n, 3) - x1(n, 0);
        const double x1dy = x1(n, 4) - x1(n, 1);
        const double x1dz = x1(n, 5) - x1(n, 2);
        const double invr1 =
            1.0 / std::sqrt(x1dx * x1dx + x1dy * x1dy + x1dz * x1dz);
        const double deriv_x1 = (x1(n, 0) - x1(n, 3)) * invr1 * invr1 * invr1;
        for (Eigen::Index m = 0; m < n2; ++m) {
            const double x2dx = x2(m, 3) - x2(m, 0);
            const double x2dy = x2(m, 4) - x2(m, 1);
            const double x2dz = x2(m, 5) - x2(m, 2);
            const double invr2 =
                1.0 / std::sqrt(x2dx * x2dx + x2dy * x2dy + x2dz * x2dz);
            const double deriv2 = (x2(m, 0) - x2(m, 3)) * invr2 * invr2 * invr2;
            const double rdiff = invr1 - invr2;
            d1_ref(n, m) = -4.0 * l2rec * deriv_x1 * rdiff;
            d2_ref(n, m) = -4.0 * l2rec * (-rdiff) * deriv2;
            d12_ref(n, m) = -4.0 * l2rec * deriv_x1 * deriv2;
        }
    }

    for (Eigen::Index i = 0; i < d1_ref.size(); ++i) {
        EXPECT_EQ(derivatives.D1[0].data()[i], d1_ref.data()[i]);
        EXPECT_EQ(derivatives.D2[0].data()[i], d2_ref.data()[i]);
        EXPECT_EQ(derivatives.D12[0].data()[i], d12_ref.data()[i]);
        EXPECT_EQ(derivatives_pt.D1[0].data()[i], -d1_ref.data()[i]);
        EXPECT_EQ(derivatives_pt.D2[0].data()[i], -d2_ref.data()[i]);
        EXPECT_EQ(derivatives_pt.D12[0].data()[i], -d12_ref.data()[i]);
        EXPECT_EQ(derivatives_pt.D1[1].data()[i], 0.0);
        EXPECT_EQ(derivatives_pt.D2[1].data()[i], 0.0);
        EXPECT_EQ(derivatives_pt.D12[1].data()[i], 0.0);
    }
}

TEST_F(GradientTest, calculateDerivativesX1X2DiffDimV_vec)
{
    gpr::Coord x1, x2;
    gpr::FieldMatrixIdx dims1, dims2;
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>> derivatives;
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>> derivatives_pt;
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>> derivatives_ref;
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>> derivatives_pt_ref;
    gpr::FieldMatrixd lengthScale;
    uint8_t calc_options =
        OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
        OptionsForGradCalculation::D12 | OptionsForGradCalculation::D1_pt |
        OptionsForGradCalculation::D2_pt | OptionsForGradCalculation::D12_pt;

    x1.resize(2, 2 * 3);
    x2.resize(2, 2 * 3);

    dims1.resize(1, 1);
    dims2.resize(1, 1);

    lengthScale.resize(1, 2);

    derivatives_ref.D1.resize(1);
    derivatives_ref.D2.resize(1);
    derivatives_ref.D12.resize(1);
    derivatives_pt_ref.D1.resize(2);
    derivatives_pt_ref.D2.resize(2);
    derivatives_pt_ref.D12.resize(2);

    for (gpr::Index_t n = 0; n < derivatives_ref.D1.size(); ++n) {
        derivatives_ref.D1[n].resize(2, 2);
        derivatives_ref.D2[n].resize(2, 2);
        derivatives_ref.D12[n].resize(2, 2);
    }

    for (gpr::Index_t n = 0; n < derivatives_pt_ref.D1.size(); ++n) {
        derivatives_pt_ref.D1[n].resize(2, 2);
        derivatives_pt_ref.D2[n].resize(2, 2);
        derivatives_pt_ref.D12[n].resize(2, 2);
    }

    x1(0, 0) = 8.98237316483057e+000;
    x1(0, 1) = 9.93723083577204e+000;
    x1(0, 2) = 7.89441632385049e+000;
    x1(0, 3) = 7.65248322727496e+000;
    x1(0, 4) = 9.95590549457398e+000;
    x1(0, 5) = 7.87787958998366e+000;

    x1(1, 0) = 8.97856277303058e+000;
    x1(1, 1) = 9.93211628067229e+000;
    x1(1, 2) = 7.89882761414426e+000;
    x1(1, 3) = 7.64888749663556e+000;
    x1(1, 4) = 9.95517051512886e+000;
    x1(1, 5) = 7.87274215046670e+000;

    x2(0, 0) = 8.98237316483057e+000;
    x2(0, 1) = 9.93723083577204e+000;
    x2(0, 2) = 7.89441632385049e+000;
    x2(0, 3) = 7.65248322727496e+000;
    x2(0, 4) = 9.95590549457398e+000;
    x2(0, 5) = 7.87787958998366e+000;

    x2(1, 0) = 8.97856277303058e+000;
    x2(1, 1) = 9.93211628067229e+000;
    x2(1, 2) = 7.89882761414426e+000;
    x2(1, 3) = 7.64888749663556e+000;
    x2(1, 4) = 9.95517051512886e+000;
    x2(1, 5) = 7.87274215046670e+000;

    dims1(0, 0) = 1;
    dims2(0, 0) = 4;

    lengthScale.setConstant(888.953211438594e-006);

    derivatives_ref.D1[0](0, 0) = 0.00000000000000e+000;
    derivatives_ref.D1[0](0, 1) = 968.015732691209e+000;
    derivatives_ref.D1[0](1, 0) = -969.943969405563e+000;
    derivatives_ref.D1[0](1, 1) = 0.00000000000000e+000;

    derivatives_ref.D2[0](0, 0) = 0.00000000000000e+000;
    derivatives_ref.D2[0](0, 1) = -937.586882744879e+000;
    derivatives_ref.D2[0](1, 0) = 936.714863624322e+000;
    derivatives_ref.D2[0](1, 1) = 0.00000000000000e+000;

    derivatives_ref.D12[0](0, 0) = 1.61652007918101e+006;
    derivatives_ref.D12[0](0, 1) = 1.61623333966243e+006;
    derivatives_ref.D12[0](1, 0) = 1.61623333966243e+006;
    derivatives_ref.D12[0](1, 1) = 1.61594665100592e+006;

    derivatives_pt_ref.D1[0](0, 0) = 0.00000000000000e+000;
    derivatives_pt_ref.D1[0](0, 1) = 11.4485758520161e+000;
    derivatives_pt_ref.D1[0](1, 0) = -11.4465450952254e+000;
    derivatives_pt_ref.D1[0](1, 1) = 0.00000000000000e+000;

    derivatives_pt_ref.D1[1](0, 0) = 0.00000000000000e+000;
    derivatives_pt_ref.D1[1](0, 1) = -979.464308543225e+000;
    derivatives_pt_ref.D1[1](1, 0) = 981.390514500789e+000;
    derivatives_pt_ref.D1[1](1, 1) = 0.00000000000000e+000;

    derivatives_pt_ref.D2[0](0, 0) = 0.00000000000000e+000;
    derivatives_pt_ref.D2[0](0, 1) = 11.4465450952254e+000;
    derivatives_pt_ref.D2[0](1, 0) = -11.4485758520161e+000;
    derivatives_pt_ref.D2[0](1, 1) = 0.00000000000000e+000;

    derivatives_pt_ref.D2[1](0, 0) = 0.00000000000000e+000;
    derivatives_pt_ref.D2[1](0, 1) = 926.140337649654e+000;
    derivatives_pt_ref.D2[1](1, 0) = -925.266287772305e+000;
    derivatives_pt_ref.D2[1](1, 1) = 0.00000000000000e+000;

    derivatives_pt_ref.D12[0](0, 0) = -1.61652007918101e+006;
    derivatives_pt_ref.D12[0](0, 1) = -1.61623333966243e+006;
    derivatives_pt_ref.D12[0](1, 0) = -1.61623333966243e+006;
    derivatives_pt_ref.D12[0](1, 1) = -1.61594665100592e+006;

    derivatives_pt_ref.D12[1](0, 0) = 0.00000000000000e+000;
    derivatives_pt_ref.D12[1](0, 1) = 0.00000000000000e+000;
    derivatives_pt_ref.D12[1](1, 0) = 0.00000000000000e+000;
    derivatives_pt_ref.D12[1](1, 1) = 0.00000000000000e+000;

    gradient.calculateDerivativesDiffDim(x1, x2, conf_info, lengthScale, dims1,
                                         dims2, calc_options, Directions::x,
                                         derivatives, derivatives_pt);

    for (gpr::Index_t n = 0; n < derivatives_ref.D1.size(); ++n) {
        for (gpr::Index_t m = 0; m < derivatives_ref.D1[n].size(); ++m) {
            EXPECT_LE(fabs(*(derivatives.D1[n].data() + m) -
                           *(derivatives_ref.D1[n].data() + m)),
                      threshold * 1e3)
                << "Value of `D1['" << n << "][" << m
                << "]` is not equal to the expected one.";
        }
    }

    for (gpr::Index_t n = 0; n < derivatives_ref.D2.size(); ++n) {
        for (gpr::Index_t m = 0; m < derivatives_ref.D2[n].size(); ++m) {
            EXPECT_LE(fabs(*(derivatives.D2[n].data() + m) -
                           *(derivatives_ref.D2[n].data() + m)),
                      threshold * 1e3)
                << "Value of `D2['" << n << "][" << m
                << "]` is not equal to the expected one.";
        }
    }

    for (gpr::Index_t n = 0; n < derivatives_ref.D12.size(); ++n) {
        for (gpr::Index_t m = 0; m < derivatives_ref.D12[n].size(); ++m) {
            EXPECT_LE(fabs(*(derivatives.D12[n].data() + m) -
                           *(derivatives_ref.D12[n].data() + m)),
                      threshold * 1e5)
                << "Value of `D12['" << n << "][" << m
                << "]` is not equal to the expected one.";
        }
    }

    for (gpr::Index_t n = 0; n < derivatives_pt_ref.D1.size(); ++n) {
        for (gpr::Index_t m = 0; m < derivatives_pt_ref.D1[n].size(); ++m) {
            EXPECT_LE(fabs(*(derivatives_pt.D1[n].data() + m) -
                           *(derivatives_pt_ref.D1[n].data() + m)),
                      threshold * 1e3)
                << "Value of `D1_pt['" << n << "][" << m
                << "]` is not equal to the expected one.";
        }
    }

    for (gpr::Index_t n = 0; n < derivatives_pt_ref.D2.size(); ++n) {
        for (gpr::Index_t m = 0; m < derivatives_pt_ref.D2[n].size(); ++m) {
            EXPECT_LE(fabs(*(derivatives_pt.D2[n].data() + m) -
                           *(derivatives_pt_ref.D2[n].data() + m)),
                      threshold * 1e3)
                << "Value of `D2_pt['" << n << "][" << m
                << "]` is not equal to the expected one.";
        }
    }

    for (gpr::Index_t n = 0; n < derivatives_pt_ref.D12.size(); ++n) {
        for (gpr::Index_t m = 0; m < derivatives_pt_ref.D12[n].size(); ++m) {
            EXPECT_LE(fabs(*(derivatives_pt.D12[n].data() + m) -
                           *(derivatives_pt_ref.D12[n].data() + m)),
                      threshold * 1e5)
                << "Value of `D12_pt['" << n << "][" << m
                << "]` is not equal to the expected one.";
        }
    }
}

TEST_F(GradientTest, MovingAtomGradientRejectsAnIndexPastTheMovingSet)
{
    aux::Gradient gradient;
    gpr::Coord x(1, 6);
    x.setZero();
    gpr::FieldMatrixIdx dims(1, 1);
    dims(0, 0) = 16;
    gpr::FieldMatrixd length_scale(1, 1);
    length_scale.setOnes();
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>> derivatives;
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>> derivatives_pt;
    EXPECT_THROW(
        gradient.calculateDerivativesSameDim(
            x, x, conf_info, length_scale, dims, OptionsForGradCalculation::D1,
            derivatives, derivatives_pt),
        std::invalid_argument);
}

// The requested coordinates mix a same atom pair with different atom
// pairs. The pair type field is the sum of those pairs. Each block is
// the mixed partial of the squared inverse distance feature.
TEST(GradientExactnessTest,
     DiffDimPairTypeMixedDerivativeMatchesFiniteDifference)
{
    aux::Gradient gradient;
    aux::Distance distance;
    gpr::AtomsConfiguration conf;
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type.setZero();
    conf.pairtype.resize(1, 1);
    conf.pairtype.setZero();
    conf.n_pt = 1;

    gpr::Coord x1(2, 6);
    gpr::Coord x2(2, 6);
    x1 << 0.2, -0.4, 0.3, 1.5, 0.2, -0.6, -0.3, 0.5, 0.1, 0.8, -0.4, 0.7;
    x2 << 0.4, 0.15, -0.25, 1.3, -0.3, 0.4, 0.05, -0.35, 0.2, 1.7, 0.6, -0.15;

    gpr::FieldMatrixd length_scale(1, 1);
    length_scale(0, 0) = 0.7;

    const uint8_t calc_options =
        OptionsForGradCalculation::D12 | OptionsForGradCalculation::D12_pt;
    gpr::FieldMatrixIdx dims1(2, 1);
    gpr::FieldMatrixIdx dims2(2, 1);
    dims1(0, 0) = 1;
    dims1(1, 0) = 4;
    dims2(0, 0) = 2;
    dims2(1, 0) = 5;

    auto assemble =
        [&](const gpr::FieldMatrixIdx& left, const gpr::FieldMatrixIdx& right,
            gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& derivatives,
            gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& derivatives_pt) {
            derivatives.D1.clear();
            derivatives.D2.clear();
            derivatives.D12.clear();
            gradient.calculateDerivativesDiffDim(
                x1, x2, conf, length_scale, left, right, calc_options,
                Directions::x, derivatives, derivatives_pt);
        };

    gpr::Derivatives<std::vector<gpr::FieldMatrixd>> joint;
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>> joint_pt;
    assemble(dims1, dims2, joint, joint_pt);
    ASSERT_EQ(joint.D12.size(), 4u);
    ASSERT_EQ(joint_pt.D12.size(), 1u);

    auto close = [](double got, double expected, double relative,
                    const char* label) {
        const double scale = std::max(1.0, std::fabs(expected));
        EXPECT_NEAR(got, expected, relative * scale) << label;
    };

    gpr::FieldMatrixd pair_sum = gpr::FieldMatrixd::Zero(x1.rows(), x2.rows());
    std::size_t block = 0;
    for (Eigen::Index a = 0; a < dims1.size(); ++a) {
        for (Eigen::Index b = 0; b < dims2.size(); ++b) {
            gpr::FieldMatrixIdx one_left(1, 1);
            gpr::FieldMatrixIdx one_right(1, 1);
            one_left(0, 0) = dims1(a, 0);
            one_right(0, 0) = dims2(b, 0);
            gpr::Derivatives<std::vector<gpr::FieldMatrixd>> single;
            gpr::Derivatives<std::vector<gpr::FieldMatrixd>> single_pt;
            assemble(one_left, one_right, single, single_pt);
            ASSERT_EQ(single.D12.size(), 1u);
            ASSERT_EQ(single_pt.D12.size(), 1u);
            for (Eigen::Index n = 0; n < joint.D12[block].rows(); ++n) {
                for (Eigen::Index m = 0; m < joint.D12[block].cols(); ++m) {
                    close(joint.D12[block](n, m), single.D12[0](n, m), 1e-12,
                          "coordinate block");
                }
            }
            pair_sum += single_pt.D12[0];
            ++block;
        }
    }
    for (Eigen::Index n = 0; n < joint_pt.D12[0].rows(); ++n) {
        for (Eigen::Index m = 0; m < joint_pt.D12[0].cols(); ++m) {
            close(joint_pt.D12[0](n, m), pair_sum(n, m), 1e-12,
                  "pair type sum");
        }
    }

    const double step = 1e-6;
    gpr::FieldMatrixd finite_sum =
        gpr::FieldMatrixd::Zero(x1.rows(), x2.rows());
    block = 0;
    for (Eigen::Index a = 0; a < dims1.size(); ++a) {
        for (Eigen::Index b = 0; b < dims2.size(); ++b) {
            const Eigen::Index left_col = dims1(a, 0) - 1;
            const Eigen::Index right_col = dims2(b, 0) - 1;
            gpr::Coord x1_plus = x1;
            gpr::Coord x1_minus = x1;
            gpr::Coord x2_plus = x2;
            gpr::Coord x2_minus = x2;
            x1_plus.col(left_col).array() += step;
            x1_minus.col(left_col).array() -= step;
            x2_plus.col(right_col).array() += step;
            x2_minus.col(right_col).array() -= step;
            auto feature = [&](const gpr::Coord& left,
                               const gpr::Coord& right) {
                gpr::FieldMatrixd dist;
                distance.dist_at(left, right, conf, length_scale, dist, false);
                return dist;
            };
            const gpr::FieldMatrixd finite =
                (feature(x1_plus, x2_plus) - feature(x1_plus, x2_minus) -
                 feature(x1_minus, x2_plus) + feature(x1_minus, x2_minus)) /
                (4.0 * step * step);
            double largest = 0.0;
            for (Eigen::Index n = 0; n < finite.rows(); ++n) {
                for (Eigen::Index m = 0; m < finite.cols(); ++m) {
                    close(joint.D12[block](n, m), finite(n, m), 1e-5,
                          "finite difference");
                    largest = std::max(largest, std::fabs(finite(n, m)));
                }
            }
            EXPECT_GT(largest, 1e-4);
            finite_sum += finite;
            ++block;
        }
    }
    for (Eigen::Index n = 0; n < joint_pt.D12[0].rows(); ++n) {
        for (Eigen::Index m = 0; m < joint_pt.D12[0].cols(); ++m) {
            close(joint_pt.D12[0](n, m), -finite_sum(n, m), 1e-5,
                  "pair type finite difference");
        }
    }
}

// Two moving atoms share one pair type. One frozen atom of that pair
// type sits off the moving pair, so the coordinates are not symmetric
// and the two mixed partials do not cancel. dims1 is {1} and dims2 is
// {2, 5}: one same atom pair and one distinct atom pair accumulate
// into D12_pt. The summed finite difference stays away from zero, so
// an all zero D12_pt cannot pass.
TEST(GradientExactnessTest, DiffDimPairTypeMixedDerivativeDoesNotCancel)
{
    aux::Gradient gradient;
    aux::Distance distance;
    gpr::AtomsConfiguration conf;
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type.setZero();
    conf.atoms_froz_active.resize(1);
    conf.atoms_froz_active.type.setZero();
    conf.atoms_froz_active.positions(0, 0) = 0.35;
    conf.atoms_froz_active.positions(0, 1) = -1.25;
    conf.atoms_froz_active.positions(0, 2) = 0.55;
    conf.pairtype.resize(1, 1);
    conf.pairtype.setZero();
    conf.n_pt = 1;

    gpr::Coord x1(2, 6);
    gpr::Coord x2(2, 6);
    x1 << 0.2, -0.4, 0.3, 1.5, 0.2, -0.6, -0.3, 0.5, 0.1, 0.8, -0.4, 0.7;
    x2 << 0.4, 0.15, -0.25, 1.3, -0.3, 0.4, 0.05, -0.35, 0.2, 1.7, 0.6, -0.15;

    gpr::FieldMatrixd length_scale(1, 1);
    length_scale(0, 0) = 0.7;

    const uint8_t calc_options =
        OptionsForGradCalculation::D12 | OptionsForGradCalculation::D12_pt;
    gpr::FieldMatrixIdx dims1(1, 1);
    gpr::FieldMatrixIdx dims2(2, 1);
    dims1(0, 0) = 1;
    dims2(0, 0) = 2;
    dims2(1, 0) = 5;

    gpr::Derivatives<std::vector<gpr::FieldMatrixd>> joint;
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>> joint_pt;
    gradient.calculateDerivativesDiffDim(x1, x2, conf, length_scale, dims1,
                                         dims2, calc_options, Directions::x,
                                         joint, joint_pt);
    ASSERT_EQ(joint_pt.D12.size(), 1u);

    const double step = 1e-6;
    gpr::FieldMatrixd finite_sum =
        gpr::FieldMatrixd::Zero(x1.rows(), x2.rows());
    for (Eigen::Index b = 0; b < dims2.size(); ++b) {
        const Eigen::Index left_col = dims1(0, 0) - 1;
        const Eigen::Index right_col = dims2(b, 0) - 1;
        gpr::Coord x1_plus = x1;
        gpr::Coord x1_minus = x1;
        gpr::Coord x2_plus = x2;
        gpr::Coord x2_minus = x2;
        x1_plus.col(left_col).array() += step;
        x1_minus.col(left_col).array() -= step;
        x2_plus.col(right_col).array() += step;
        x2_minus.col(right_col).array() -= step;
        auto feature = [&](const gpr::Coord& left, const gpr::Coord& right) {
            gpr::FieldMatrixd dist;
            distance.dist_at(left, right, conf, length_scale, dist, false);
            return dist;
        };
        finite_sum +=
            (feature(x1_plus, x2_plus) - feature(x1_plus, x2_minus) -
             feature(x1_minus, x2_plus) + feature(x1_minus, x2_minus)) /
            (4.0 * step * step);
    }

    EXPECT_GT(std::fabs(finite_sum(0, 0)), 1e-4);
    const double expected = -finite_sum(0, 0);
    const double scale = std::max(1.0, std::fabs(expected));
    EXPECT_NEAR(joint_pt.D12[0](0, 0), expected, 1e-5 * scale);
}

} /* namespace tests */
} /* namespace gpr */
