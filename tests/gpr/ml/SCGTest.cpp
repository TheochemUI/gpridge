//
//  SCGTest.cpp
//  gpr_dimer
//
//  Created by Maxim Masterov on 25/11/2020.
//

#include "SCGTest.h"

#include "../../gpr/ml/GaussianProcessRegressionTest.h"

namespace tests {

SCGTest::SCGTest()
{
    threshold = 1e3 * DBL_EPSILON;  // The reference values in F_rot_ref
                                    // are taken from the Matlab code.
                                    // Due to difference in the precision
                                    // between C++ and Matlab, we are
                                    // scaling the threshold by 1e3.
}

SCGTest::~SCGTest() { }

TEST_F(SCGTest, optimization)
{
    gpr::GaussianProcessRegression gpr_model;
    Eigen::VectorXd w(3);
    Eigen::VectorXd y(14);
    Eigen::MatrixXd x(14, 7);
    Eigen::VectorXd w_ref(3);
    gpr::SexpAt sexpat_cov_func;
    gpr::gpcf_constant const_cov_fun;
    ConfInfo conf_info;
    gpr::LikGaussian lik_gaussian;
    gpr::PriorParameters parameters;
    GPRSetup gpr_parameters;

    uint8_t report_level = 0;
    Index_t max_iter = 400;
    double lambda_limit = 1e20;
    double function_tolerance = 1e-4;
    double solution_tolerance = 1e-4;

    sexpat_cov_func.getLengthScaleRef().resize(1, 2);
    conf_info.conf_fro.resize(1, 26 * 3);
    conf_info.atomtype_fro.resize(1, 26);
    conf_info.atomtype_mov.resize(1, 2);
    conf_info.pairtype.resize(2, 2);

    w_ref(0) = -11.7150224969728e+000;
    w_ref(1) = 15.3888257106399e-003;
    w_ref(2) = -3.44764255084076e+000;

    w(0) = -18.7861445569979e+000;
    w(1) = -7.02546595438817e+000;
    w(2) = -7.02546595438817e+000;

    y(0) = 0.00000000000000e+000;
    y(1) = 370.498489473903e-006;
    y(2) = 22.2174753484639e-003;
    y(3) = 21.4452456338877e-003;
    y(4) = -22.2402530044595e-003;
    y(5) = -33.1231900862804e-003;
    y(6) = 18.5353722102027e-003;
    y(7) = 28.3157675762483e-003;
    y(8) = -17.3837548235882e-003;
    y(9) = -15.8030003032378e-003;
    y(10) = 21.9137885404279e-003;
    y(11) = 20.8628464314946e-003;
    y(12) = -25.8161071576406e-003;
    y(13) = -38.3251019392285e-003;

    x(0, 0) = 8.98237316483057e+000;
    x(0, 1) = 9.93723083577204e+000;
    x(0, 2) = 7.89441632385049e+000;
    x(1, 0) = 8.97856277303058e+000;
    x(1, 1) = 9.93211628067229e+000;
    x(1, 2) = 7.89882761414426e+000;
    x(2, 0) = 8.98237316483057e+000;
    x(2, 1) = 9.93723083577204e+000;
    x(2, 2) = 7.89441632385049e+000;
    x(3, 0) = 8.97856277303058e+000;
    x(3, 1) = 9.93211628067229e+000;
    x(3, 2) = 7.89882761414426e+000;
    x(4, 0) = 8.98237316483057e+000;
    x(4, 1) = 9.93723083577204e+000;
    x(4, 2) = 7.89441632385049e+000;
    x(5, 0) = 8.97856277303058e+000;
    x(5, 1) = 9.93211628067229e+000;
    x(5, 2) = 7.89882761414426e+000;
    x(6, 0) = 8.98237316483057e+000;
    x(6, 1) = 9.93723083577204e+000;
    x(6, 2) = 7.89441632385049e+000;
    x(7, 0) = 8.97856277303058e+000;
    x(7, 1) = 9.93211628067229e+000;
    x(7, 2) = 7.89882761414426e+000;
    x(8, 0) = 8.98237316483057e+000;
    x(8, 1) = 9.93723083577204e+000;
    x(8, 2) = 7.89441632385049e+000;
    x(9, 0) = 8.97856277303058e+000;
    x(9, 1) = 9.93211628067229e+000;
    x(9, 2) = 7.89882761414426e+000;
    x(10, 0) = 8.98237316483057e+000;
    x(10, 1) = 9.93723083577204e+000;
    x(10, 2) = 7.89441632385049e+000;
    x(11, 0) = 8.97856277303058e+000;
    x(11, 1) = 9.93211628067229e+000;
    x(11, 2) = 7.89882761414426e+000;
    x(12, 0) = 8.98237316483057e+000;
    x(12, 1) = 9.93723083577204e+000;
    x(12, 2) = 7.89441632385049e+000;
    x(13, 0) = 8.97856277303058e+000;
    x(13, 1) = 9.93211628067229e+000;
    x(13, 2) = 7.89882761414426e+000;

    x(0, 3) = 7.65248322727496e+000;
    x(0, 4) = 9.95590549457398e+000;
    x(0, 5) = 7.87787958998366e+000;
    x(1, 3) = 7.64888749663556e+000;
    x(1, 4) = 9.95517051512886e+000;
    x(1, 5) = 7.87274215046670e+000;
    x(2, 3) = 7.65248322727496e+000;
    x(2, 4) = 9.95590549457398e+000;
    x(2, 5) = 7.87787958998366e+000;
    x(3, 3) = 7.64888749663556e+000;
    x(3, 4) = 9.95517051512886e+000;
    x(3, 5) = 7.87274215046670e+000;
    x(4, 3) = 7.65248322727496e+000;
    x(4, 4) = 9.95590549457398e+000;
    x(4, 5) = 7.87787958998366e+000;
    x(5, 3) = 7.64888749663556e+000;
    x(5, 4) = 9.95517051512886e+000;
    x(5, 5) = 7.87274215046670e+000;
    x(6, 3) = 7.65248322727496e+000;
    x(6, 4) = 9.95590549457398e+000;
    x(6, 5) = 7.87787958998366e+000;
    x(7, 3) = 7.64888749663556e+000;
    x(7, 4) = 9.95517051512886e+000;
    x(7, 5) = 7.87274215046670e+000;
    x(8, 3) = 7.65248322727496e+000;
    x(8, 4) = 9.95590549457398e+000;
    x(8, 5) = 7.87787958998366e+000;
    x(9, 3) = 7.64888749663556e+000;
    x(9, 4) = 9.95517051512886e+000;
    x(9, 5) = 7.87274215046670e+000;
    x(10, 3) = 7.65248322727496e+000;
    x(10, 4) = 9.95590549457398e+000;
    x(10, 5) = 7.87787958998366e+000;
    x(11, 3) = 7.64888749663556e+000;
    x(11, 4) = 9.95517051512886e+000;
    x(11, 5) = 7.87274215046670e+000;
    x(12, 3) = 7.65248322727496e+000;
    x(12, 4) = 9.95590549457398e+000;
    x(12, 5) = 7.87787958998366e+000;
    x(13, 3) = 7.64888749663556e+000;
    x(13, 4) = 9.95517051512886e+000;
    x(13, 5) = 7.87274215046670e+000;

    x(0, 6) = 0.00000000000000e+000;
    x(1, 6) = 0.00000000000000e+000;
    x(2, 6) = 1.00000000000000e+000;
    x(3, 6) = 1.00000000000000e+000;
    x(4, 6) = 2.00000000000000e+000;
    x(5, 6) = 2.00000000000000e+000;
    x(6, 6) = 3.00000000000000e+000;
    x(7, 6) = 3.00000000000000e+000;
    x(8, 6) = 4.00000000000000e+000;
    x(9, 6) = 4.00000000000000e+000;
    x(10, 6) = 5.00000000000000e+000;
    x(11, 6) = 5.00000000000000e+000;
    x(12, 6) = 6.00000000000000e+000;
    x(13, 6) = 6.00000000000000e+000;

    conf_info.conf_fro.set(
        0, 0,
        {3.19700000000000e+000, 8.13850700000000e+000, 6.97536000000000e+0000});
    conf_info.conf_fro.set(
        0, 1,
        {13.4274000000000e+000, 8.13850700000000e+000, 6.97536000000000e+0000});
    conf_info.conf_fro.set(
        0, 2,
        {3.19700000000000e+000, 11.7555000000000e+000, 6.97535900000000e+0000});
    conf_info.conf_fro.set(
        0, 3,
        {13.4274000000000e+000, 11.7555000000000e+000, 6.97535900000000e+0000});
    conf_info.conf_fro.set(
        0, 4,
        {7.03340000000000e+000, 6.33000600000000e+000, 5.74872200000000e+0000});
    conf_info.conf_fro.set(
        0, 5,
        {9.59100000000000e+000, 6.33000600000000e+000, 5.74872200000000e+0000});
    conf_info.conf_fro.set(
        0, 6,
        {4.47580000000000e+000, 9.94700300000000e+000, 5.74871700000000e+0000});
    conf_info.conf_fro.set(
        0, 7,
        {12.1486000000000e+000, 9.94700300000000e+000, 5.74871700000000e+0000});
    conf_info.conf_fro.set(
        0, 8,
        {7.03340000000000e+000, 13.5639970000000e+000, 5.74871700000000e+0000});
    conf_info.conf_fro.set(
        0, 9,
        {9.59100000000000e+000, 13.5639970000000e+000, 5.74871700000000e+0000});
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

    sexpat_cov_func.setMagnSigma2(6.93874748072254e-009);
    sexpat_cov_func.setLengthScale(888.953211438594e-006);
    sexpat_cov_func.setConfInfo(conf_info);

    const_cov_fun.setConstSigma2(1.);

    lik_gaussian.setSigma2(10.0000000000000e-009);

    parameters.setMu(0.);
    parameters.setS2(1.);
    parameters.setNu(20.);

    sexpat_cov_func.setPriorParametersGaussian(parameters);
    sexpat_cov_func.setPriorParametersSqrtt(parameters);

    const_cov_fun.setConstSigma2(1.);
    const_cov_fun.setConstSigma2prior(1.);
    gpr::Field<double> p_struct;
    //    p_struct.resize(1, 1);
    //    p_struct(0, 0) = 1.;
    //    const_cov_fun.setPStruct(p_struct);

    gpr_model.setLikGaussian(&lik_gaussian);
    gpr_parameters.jitter_sigma2 = 0.;
    gpr_parameters.deriv = 7;
    gpr_model.setParameters(gpr_parameters);
    gpr_model.setSexpAtCovarianceFunction(&sexpat_cov_func);
    gpr_model.setConstantCovarianceFunction(&const_cov_fun);

    // Setup solver
    scg.setCheckForDerivative(false);
    scg.setLambdaLimit(lambda_limit);
    scg.setMaxIterations(max_iter);
    scg.setToleranceForFunction(function_tolerance);
    scg.setToleranceForSolution(solution_tolerance);
    scg.setReportLevel(report_level);

    scg.optimize(x, y, w,
                 &gpr::GaussianProcessRegression::evaluateEnergyAndGradient,
                 gpr_model);

    for (Index_t n = 0; n < w_ref.rows(); ++n)
        EXPECT_LE(std::fabs(w(0) - w_ref(0)), function_tolerance)
            << "Components of the result vector are not "
               "equal to the expected ones.";
}
}  // namespace tests
