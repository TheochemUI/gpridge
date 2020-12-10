/*
 * AtomicDimerTest.cpp
 *
 *  Created on: 18 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "AtomicDimerTest.h"

namespace tests {

AtomicDimerTest::AtomicDimerTest()
{
    threshold = 1e3 * DBL_EPSILON;  // The reference values in F_rot_ref
                                    // are taken from the Matlab code.
                                    // Due to difference in the precision
                                    // between C++ and Matlab, we are
                                    // scaling the threshold by 1e3.
}

AtomicDimerTest::~AtomicDimerTest() { }

TEST_F(AtomicDimerTest, calculatePotential)
{
    gpr::Coord R;
    gpr::Coord R_all2;
    Eigen::VectorXd a;
    gpr::Field<double> E_R01_approx;
    gpr::Coord G_R01_approx;
    gpr::GaussianProcessRegression gpr_model;
//    gpr::LikGaussian lik_gaussian;
//    gpr::SexpatCF sexpat_cov_func;
//    gpr::ConstantCF const_cov_func;
    gpr::Coord conf_fro;
    ConfInfo conf_info;
    gpr::Field<double> E_R01_ref;
    gpr::Coord G_R01_ref;

    R.resize(2, 6);
    R_all2.resize(14, 7);
    a.resize(14);
    conf_info.conf_fro.resize(1, 26 * 3);
    conf_info.atomtype_fro.resize(1, 26);
    conf_info.atomtype_mov.resize(1, 2);
    conf_info.pairtype.resize(2, 2);

    E_R01_ref.resize(1, 2);
    G_R01_ref.resize(2, 6);

    R(0, 0) = 8.98237316483057e+000;
    R(0, 1) = 9.93723083577204e+000;
    R(0, 2) = 7.89441632385049e+000;
    R(0, 3) = 7.65248322727496e+000;
    R(0, 4) = 9.95590549457398e+000;
    R(0, 5) = 7.87787958998366e+000;

    R(1, 0) = 8.97856277303058e+000;
    R(1, 1) = 9.93211628067229e+000;
    R(1, 2) = 7.89882761414426e+000;
    R(1, 3) = 7.64888749663556e+000;
    R(1, 4) = 9.95517051512886e+000;
    R(1, 5) = 7.87274215046670e+000;

    R_all2(0, 0) = 8.98237316483057e+000;
    R_all2(0, 1) = 9.93723083577204e+000;
    R_all2(0, 2) = 7.89441632385049e+000;
    R_all2(1, 0) = 8.97856277303058e+000;
    R_all2(1, 1) = 9.93211628067229e+000;
    R_all2(1, 2) = 7.89882761414426e+000;
    R_all2(2, 0) = 8.98237316483057e+000;
    R_all2(2, 1) = 9.93723083577204e+000;
    R_all2(2, 2) = 7.89441632385049e+000;
    R_all2(3, 0) = 8.97856277303058e+000;
    R_all2(3, 1) = 9.93211628067229e+000;
    R_all2(3, 2) = 7.89882761414426e+000;
    R_all2(4, 0) = 8.98237316483057e+000;
    R_all2(4, 1) = 9.93723083577204e+000;
    R_all2(4, 2) = 7.89441632385049e+000;
    R_all2(5, 0) = 8.97856277303058e+000;
    R_all2(5, 1) = 9.93211628067229e+000;
    R_all2(5, 2) = 7.89882761414426e+000;
    R_all2(6, 0) = 8.98237316483057e+000;
    R_all2(6, 1) = 9.93723083577204e+000;
    R_all2(6, 2) = 7.89441632385049e+000;
    R_all2(7, 0) = 8.97856277303058e+000;
    R_all2(7, 1) = 9.93211628067229e+000;
    R_all2(7, 2) = 7.89882761414426e+000;
    R_all2(8, 0) = 8.98237316483057e+000;
    R_all2(8, 1) = 9.93723083577204e+000;
    R_all2(8, 2) = 7.89441632385049e+000;
    R_all2(9, 0) = 8.97856277303058e+000;
    R_all2(9, 1) = 9.93211628067229e+000;
    R_all2(9, 2) = 7.89882761414426e+000;
    R_all2(10, 0) = 8.98237316483057e+000;
    R_all2(10, 1) = 9.93723083577204e+000;
    R_all2(10, 2) = 7.89441632385049e+000;
    R_all2(11, 0) = 8.97856277303058e+000;
    R_all2(11, 1) = 9.93211628067229e+000;
    R_all2(11, 2) = 7.89882761414426e+000;
    R_all2(12, 0) = 8.98237316483057e+000;
    R_all2(12, 1) = 9.93723083577204e+000;
    R_all2(12, 2) = 7.89441632385049e+000;
    R_all2(13, 0) = 8.97856277303058e+000;
    R_all2(13, 1) = 9.93211628067229e+000;
    R_all2(13, 2) = 7.89882761414426e+000;

    R_all2(0, 3) = 7.65248322727496e+000;
    R_all2(0, 4) = 9.95590549457398e+000;
    R_all2(0, 5) = 7.87787958998366e+000;
    R_all2(1, 3) = 7.64888749663556e+000;
    R_all2(1, 4) = 9.95517051512886e+000;
    R_all2(1, 5) = 7.87274215046670e+000;
    R_all2(2, 3) = 7.65248322727496e+000;
    R_all2(2, 4) = 9.95590549457398e+000;
    R_all2(2, 5) = 7.87787958998366e+000;
    R_all2(3, 3) = 7.64888749663556e+000;
    R_all2(3, 4) = 9.95517051512886e+000;
    R_all2(3, 5) = 7.87274215046670e+000;
    R_all2(4, 3) = 7.65248322727496e+000;
    R_all2(4, 4) = 9.95590549457398e+000;
    R_all2(4, 5) = 7.87787958998366e+000;
    R_all2(5, 3) = 7.64888749663556e+000;
    R_all2(5, 4) = 9.95517051512886e+000;
    R_all2(5, 5) = 7.87274215046670e+000;
    R_all2(6, 3) = 7.65248322727496e+000;
    R_all2(6, 4) = 9.95590549457398e+000;
    R_all2(6, 5) = 7.87787958998366e+000;
    R_all2(7, 3) = 7.64888749663556e+000;
    R_all2(7, 4) = 9.95517051512886e+000;
    R_all2(7, 5) = 7.87274215046670e+000;
    R_all2(8, 3) = 7.65248322727496e+000;
    R_all2(8, 4) = 9.95590549457398e+000;
    R_all2(8, 5) = 7.87787958998366e+000;
    R_all2(9, 3) = 7.64888749663556e+000;
    R_all2(9, 4) = 9.95517051512886e+000;
    R_all2(9, 5) = 7.87274215046670e+000;
    R_all2(10, 3) = 7.65248322727496e+000;
    R_all2(10, 4) = 9.95590549457398e+000;
    R_all2(10, 5) = 7.87787958998366e+000;
    R_all2(11, 3) = 7.64888749663556e+000;
    R_all2(11, 4) = 9.95517051512886e+000;
    R_all2(11, 5) = 7.87274215046670e+000;
    R_all2(12, 3) = 7.65248322727496e+000;
    R_all2(12, 4) = 9.95590549457398e+000;
    R_all2(12, 5) = 7.87787958998366e+000;
    R_all2(13, 3) = 7.64888749663556e+000;
    R_all2(13, 4) = 9.95517051512886e+000;
    R_all2(13, 5) = 7.87274215046670e+000;

    R_all2(0, 6) = 0.00000000000000e+000;
    R_all2(1, 6) = 0.00000000000000e+000;
    R_all2(2, 6) = 1.00000000000000e+000;
    R_all2(3, 6) = 1.00000000000000e+000;
    R_all2(4, 6) = 2.00000000000000e+000;
    R_all2(5, 6) = 2.00000000000000e+000;
    R_all2(6, 6) = 3.00000000000000e+000;
    R_all2(7, 6) = 3.00000000000000e+000;
    R_all2(8, 6) = 4.00000000000000e+000;
    R_all2(9, 6) = 4.00000000000000e+000;
    R_all2(10, 6) = 5.00000000000000e+000;
    R_all2(11, 6) = 5.00000000000000e+000;
    R_all2(12, 6) = 6.00000000000000e+000;
    R_all2(13, 6) = 6.00000000000000e+000;

    a(0) = 70.4595903686042e+000;
    a(1) = -70.4559397222489e+000;
    a(2) = -126.589571024787e+000;
    a(3) = 150.530218499774e+000;
    a(4) = 170.083879912637e+000;
    a(5) = -189.746547307559e+000;
    a(6) = -213.870182712076e+000;
    a(7) = 230.956418369173e+000;
    a(8) = -297.533388526113e+000;
    a(9) = 277.300133822936e+000;
    a(10) = 13.9525198853451e+000;
    a(11) = -390.293526144286e-003;
    a(12) = 275.824432578006e+000;
    a(13) = -298.995459107190e+000;

    conf_info.conf_fro.set(
        0, 0,
        {3.19700000000000e+000, 8.13850700000000e+000, 6.97536000000000e+000});
    conf_info.conf_fro.set(
        0, 1,
        {13.4274000000000e+000, 8.13850700000000e+000, 6.97536000000000e+000});
    conf_info.conf_fro.set(
        0, 2,
        {3.19700000000000e+000, 11.7555000000000e+000, 6.97535900000000e+000});
    conf_info.conf_fro.set(
        0, 3,
        {13.4274000000000e+000, 11.7555000000000e+000, 6.97535900000000e+000});
    conf_info.conf_fro.set(
        0, 4,
        {7.03340000000000e+000, 6.33000600000000e+000, 5.74872200000000e+000});
    conf_info.conf_fro.set(
        0, 5,
        {9.59100000000000e+000, 6.33000600000000e+000, 5.74872200000000e+000});
    conf_info.conf_fro.set(
        0, 6,
        {4.47580000000000e+000, 9.94700300000000e+000, 5.74871700000000e+000});
    conf_info.conf_fro.set(
        0, 7,
        {12.1486000000000e+000, 9.94700300000000e+000, 5.74871700000000e+000});
    conf_info.conf_fro.set(
        0, 8,
        {7.03340000000000e+000, 13.5639970000000e+000, 5.74871700000000e+000});
    conf_info.conf_fro.set(
        0, 9,
        {9.59100000000000e+000, 13.5639970000000e+000, 5.74871700000000e+000});
    conf_info.conf_fro.set(
        0, 10,
        {5.75460000000000e+000, 8.13850400000000e+000, 4.46117600000000e+000});
    conf_info.conf_fro.set(
        0, 11,
        {8.31220000000000e+000, 8.13850400000000e+000, 4.46117600000000e+000});
    conf_info.conf_fro.set(
        0, 12,
        {10.8698000000000e+000, 8.13850400000000e+000, 4.46117600000000e+000});
    conf_info.conf_fro.set(
        0, 13,
        {5.75460000000000e+000, 11.7555000000000e+000, 4.46117200000000e+000});
    conf_info.conf_fro.set(
        0, 14,
        {8.31220000000000e+000, 11.7555000000000e+000, 4.46117200000000e+000});
    conf_info.conf_fro.set(
        0, 15,
        {10.8698000000000e+000, 11.7555000000000e+000, 4.46117200000000e+000});
    conf_info.conf_fro.set(
        0, 16,
        {7.03340000000000e+000, 9.94700000000000e+000, 3.19700000000000e+000});
    conf_info.conf_fro.set(
        0, 17,
        {9.59100000000000e+000, 9.94700000000000e+000, 3.19700000000000e+000});
    conf_info.conf_fro.set(
        0, 18,
        {5.75460000000000e+000, 8.13850700000000e+000, 6.97536000000000e+000});
    conf_info.conf_fro.set(
        0, 19,
        {8.31220000000000e+000, 8.13850700000000e+000, 6.97536000000000e+000});
    conf_info.conf_fro.set(
        0, 20,
        {10.8698000000000e+000, 8.13850700000000e+000, 6.97536000000000e+000});
    conf_info.conf_fro.set(
        0, 21,
        {5.75460000000000e+000, 11.7555000000000e+000, 6.97535900000000e+000});
    conf_info.conf_fro.set(
        0, 22,
        {8.31220000000000e+000, 11.7555000000000e+000, 6.97535900000000e+000});
    conf_info.conf_fro.set(
        0, 23,
        {10.8698000000000e+000, 11.7555000000000e+000, 6.97535900000000e+000});
    conf_info.conf_fro.set(
        0, 24,
        {7.03340000000000e+000, 9.94700300000000e+000, 5.74871700000000e+000});
    conf_info.conf_fro.set(
        0, 25,
        {9.59100000000000e+000, 9.94700300000000e+000, 5.74871700000000e+000});

    conf_info.atomtype_mov.set(0);
    conf_info.atomtype_fro.set(1);

    conf_info.pairtype(0, 0) = 0;
    conf_info.pairtype(0, 1) = 1;
    conf_info.pairtype(1, 0) = 1;
    conf_info.pairtype(1, 1) = EMPTY;

    conf_info.n_pt = 2;

//    lik_gaussian.setSigma2(10.0000000000000e-009);

//    const_cov_func.setConstSigma2(1.);
//
//    sexpat_cov_func.getLengthScaleRef().resize(1, 2);
//    sexpat_cov_func.getLengthScaleRef()(0, 0) = 1.01550784341955e+000;
//    sexpat_cov_func.getLengthScaleRef()(0, 1) = 31.8205633854612e-003;
//    sexpat_cov_func.setMagnSigma2(8.17015647431529e-006);
//    sexpat_cov_func.setConfInfo(conf_info);

//    gpr_model.setLikGaussian(&lik_gaussian);
//    gpr_model.setSexpAtCovarianceFunction(&sexpat_cov_func);
//    gpr_model.setConstantCovarianceFunction(&const_cov_func);
//    dimer.setGPRModel(&gpr_model);
    
    dimer.getGPRModel()->getLikGaussian()->setSigma2(10.0000000000000e-009);
    
    dimer.getGPRModel()->getConstantCovarianceFunction()->setConstSigma2(1.);

    dimer.getGPRModel()->getSexpAtCovarianceFunction()->getLengthScaleRef().resize(1, 2);
    dimer.getGPRModel()->getSexpAtCovarianceFunction()->getLengthScaleRef()(0, 0) = 1.01550784341955e+000;
    dimer.getGPRModel()->getSexpAtCovarianceFunction()->getLengthScaleRef()(0, 1) = 31.8205633854612e-003;
    dimer.getGPRModel()->getSexpAtCovarianceFunction()->setMagnSigma2(8.17015647431529e-006);
    dimer.getGPRModel()->getSexpAtCovarianceFunction()->setConfInfo(conf_info);
    
    dimer.getGPRModel()->setDeriv(7);
    dimer.getGPRModel()->setJitterSigma2(0.);

    E_R01_ref(0, 0) = -704.595901167195e-009;
    E_R01_ref(0, 1) = 371.203048873380e-006;

    G_R01_ref(0, 0) = 22.2187412441741e-003;
    G_R01_ref(0, 1) = -22.2419538432585e-003;
    G_R01_ref(0, 2) = 18.5375109120299e-003;
    G_R01_ref(0, 3) = -17.3807794897030e-003;
    G_R01_ref(0, 4) = 21.9136490152291e-003;
    G_R01_ref(0, 5) = -25.8188654019664e-003;

    G_R01_ref(1, 0) = 21.4437403317027e-003;
    G_R01_ref(1, 1) = -33.1212926208074e-003;
    G_R01_ref(1, 2) = 28.3134580120646e-003;
    G_R01_ref(1, 3) = -15.8057733045760e-003;
    G_R01_ref(1, 4) = 20.8628503344299e-003;
    G_R01_ref(1, 5) = -38.3221119846374e-003;

    dimer.calculatePotential(R, R_all2, a, E_R01_approx, G_R01_approx);

    EXPECT_EQ(E_R01_approx.getNi(), E_R01_ref.getNi())
        << "Number of rows in the field of energy is not equal to the "
           "expected one.";

    EXPECT_EQ(E_R01_approx.getNj(), E_R01_ref.getNj())
        << "Number of columns in the field of energy is not equal to the "
           "expected one.";

    EXPECT_EQ(G_R01_approx.getNi(), G_R01_ref.getNi())
        << "Number of rows in the field of gradients is not equal to the "
           "expected one.";

    EXPECT_EQ(G_R01_approx.getNj(), G_R01_ref.getNj())
        << "Number of columns in the field of gradients is not equal to the "
           "expected one.";

    for (Index_t i = 0; i < E_R01_approx.getNi(); ++i) {
        for (Index_t j = 0; j < E_R01_approx.getNj(); ++j) {
            EXPECT_LE(std::fabs(E_R01_approx(i, j) - E_R01_ref(i, j)),
                      threshold)
                << "Element (" << i << ", " << j
                << ") in the field of energy "
                   "is not equal to the expected one.";
        }
    }

    for (Index_t i = 0; i < G_R01_approx.getNi(); ++i) {
        for (Index_t j = 0; j < G_R01_approx.getNj(); ++j) {
            EXPECT_LE(std::fabs(G_R01_approx(i, j) - G_R01_ref(i, j)),
                      threshold)
                << "Element (" << i << ", " << j
                << ") in the field of gradients "
                   "is not equal to the expected one.";
        }
    }
}
} /* namespace tests */
