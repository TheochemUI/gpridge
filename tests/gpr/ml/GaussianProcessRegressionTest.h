/*
 * GaussianProcessRegressionTest.h
 *
 *  Created on: 16 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_GAUSSIANPROCESSREGRESSIONTEST_H_
#define TESTS_GAUSSIANPROCESSREGRESSIONTEST_H_

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cstdint>

#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../managers/io/FileManager.h"

namespace gpr {
namespace tests {

class GaussianProcessRegressionTest : public gpr::GaussianProcessRegression,
                                      public ::testing::Test {
public:
    GaussianProcessRegressionTest();
    virtual ~GaussianProcessRegressionTest();

    // report_level is private on the model. TEST_F subclasses are not
    // friends, so the stored level is read from this friend.
    static std::uint8_t storedReportLevel(
        const gpr::GaussianProcessRegression& model)
    {
        return model.report_level;
    }

    gpr::EigenMatrix x1;
    gpr::EigenMatrix x2;
    Eigen::VectorXd x1_ind;
    Eigen::VectorXd x2_ind;
    gpr::AtomsConfiguration conf_info;
    io::FileManager io_manager;

    double threshold;  // Epsilon for comparison operators.

    // TEST_F generates a subclass, and friendship is not inherited, so the
    // private gradient is reached from this member.
    void callGradientWithoutFactor(const Eigen::VectorXd& alpha,
                                   const gpr::EigenMatrix& inverse,
                                   gpr::FieldMatrixd& gdata,
                                   gpr::FieldMatrixd& gprior);
    void setPriorFreeMarginalLikelihood(bool prior_free);
    void setTrainingCholeskyFactorForTesting(const gpr::EigenMatrix& factor);
    void callAppendLikelihoodNoiseGradient(const Eigen::VectorXd& alpha,
                                           const gpr::EigenMatrix& invC,
                                           const gpr::EigenMatrix& L_factor,
                                           bool use_solve_based_trace,
                                           gpr::FieldMatrixd& gdata,
                                           gpr::FieldMatrixd& gprior) const;
    // The SCG-stall latch is private state of another model.
    static void latchScgStall(gpr::GaussianProcessRegression& model,
                              std::size_t dim);
    static bool scgStallLatched(const gpr::GaussianProcessRegression& model,
                                std::size_t dim);
    // The dual alpha-K the predictor contracts, and the alpha-K of the
    // local active set refit at a query, are private posterior state.
    const gpr::SexpatCF::PreparedAlphaK& hssvdDualAlphaKForTesting() const;
    bool prepareHssvdLocalMeanForTesting(
        const gpr::Coord& position, Eigen::Index& config_count,
        gpr::SexpatCF::PreparedAlphaK& local_mean) const;
    // Replaces a fitted dual basis with the primal affine basis the dual
    // factorize skipped, then checks mixture modes refuse that product.
    void verifyPrimalHssvdRefusesMixtureCurvature();
    // A descriptor gradient outside the double range is private weight
    // state. The prepared block has to refuse it.
    void verifyNonFiniteDescriptorGradientRefusesPreparedMeanHessian();
    // The background posterior moments the active posterior reads directly,
    // without a checked public entry in front of them.
    static void backgroundPosteriorCovariance(
        gpr::GaussianProcessRegression& model,
        const gpr::EigenMatrix& positions, gpr::EigenMatrix& covariance);
    static void backgroundMarginalAndCrossCovariance(
        gpr::GaussianProcessRegression& model, const gpr::EigenMatrix& left,
        const gpr::EigenMatrix& right, gpr::EigenMatrix& diagonal,
        gpr::EigenMatrix& cross);
    static double backgroundFunctionalVariance(
        gpr::GaussianProcessRegression& model,
        const gpr::EigenMatrix& positions, const Eigen::VectorXd& weights);
};

} /* namespace tests */
} /* namespace gpr */

#endif /* TESTS_GAUSSIANPROCESSREGRESSIONTEST_H_ */
