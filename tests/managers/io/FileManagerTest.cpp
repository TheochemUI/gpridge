/*
 * FileManagerTest.cpp
 *
 *  Created on: 17 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "FileManagerTest.h"

#include <cmath>

namespace tests {

FileManagerTest::FileManagerTest()
{
    // TODO Auto-generated constructor stub
}

FileManagerTest::~FileManagerTest()
{
    // TODO Auto-generated destructor stub
}

TEST_F(FileManagerTest, ReadInputFile)
{
    Parameters parameters;

    io_manager.readInputFile("tests/managers/io/input_test.txt", parameters);

    EXPECT_EQ(parameters.i_dist.value, 1)
        << "Parameter 'i_dist' from the input file was not read correctly.";

    EXPECT_LE(std::fabs(parameters.dist_sp.value[0] - 0.02), DBL_EPSILON)
        << "Parameter 'dist_sp[0]' from the input file was not read correctly.";
    EXPECT_LE(std::fabs(parameters.dist_sp.value[1] - 0.3), DBL_EPSILON)
        << "Parameter 'dist_sp[1]' from the input file was not read correctly.";
    EXPECT_LE(std::fabs(parameters.dist_sp.value[2] - 1.), DBL_EPSILON)
        << "Parameter 'dist_sp[2]' from the input file was not read correctly.";
    EXPECT_LE(std::fabs(parameters.dist_sp.value[3] - 3.), DBL_EPSILON)
        << "Parameter 'dist_sp[3]' from the input file was not read correctly.";

    EXPECT_EQ(parameters.method_rot.value, "@rot_iter_lbfgs")
        << "Parameter 'method_rot' from the input file was not read correctly.";

    EXPECT_LE(std::fabs(parameters.ratio_at_limit.value - 0.666666666666667),
              DBL_EPSILON)
        << "Parameter 'ratio_at_limit' from the input file was not read "
           "correctly.";

    EXPECT_EQ(parameters.num_bigiter.value, 300)
        << "Parameter 'num_bigiter' from the input file was not read "
           "correctly.";
}

TEST_F(FileManagerTest, ReadDataFile)
{
    io::FileManager fm;
    gpr::Field<double> orient_init, orient_start;
    std::map<std::string, gpr::Field<double>*> dict;
    std::vector<std::vector<double> > orient_init_ref(1,
                                                      std::vector<double>(6));
    std::vector<std::vector<double> > orient_start_ref(10,
                                                       std::vector<double>(6));

    dict["orient_init"] = &orient_init;
    dict["orient_start"] = &orient_start;

    fm.readDataFile("input/orients_CuH2.dat", dict);

    // Reference values
    orient_init_ref = {
        {-0.381039, -0.511456, 0.441129, -0.359573, -0.073498, -0.513744}};
    orient_start_ref = {
        {0.094911, 0.326691, -0.708350, 0.512987, 0.034498, 0.140754},
        {0.584016, -0.375815, -0.643878, 0.361074, -0.488645, 0.205847},
        {-0.204096, -0.001698, 0.585608, -0.113094, -0.126572, -0.501036},
        {0.368817, 0.303383, 0.534206, 0.781621, -0.416631, 0.517071},
        {-0.094258, 0.228347, -0.090641, -0.104941, 0.207888, 0.304091},
        {0.427909, 0.331326, -0.310068, -0.673247, -0.059463, -0.404644},
        {0.384898, 0.155268, -0.042401, -0.634946, 0.445088, 0.360445},
        {0.305213, 0.100245, -0.517942, 0.865130, 0.309991, 0.756705},
        {0.483125, 0.284575, -0.292631, 0.016506, -0.306115, 0.078542},
        {-0.612526, 0.055407, -0.624858, -0.001321, -0.413484, -0.448301}};

    for (std::pair<std::string, gpr::Field<double>*> elt: dict) {
        for (Index_t n = 0; n < elt.second->getNi(); ++n) {
            for (Index_t m = 0; m < elt.second->getNj(); ++m) {
                double value = elt.second->operator()(n, m);
                double ref_value = 0.;
                if (elt.first == "orient_init") {
                    ref_value = orient_init_ref[n][m];
                }
                if (elt.first == "orient_start") {
                    ref_value = orient_start_ref[n][m];
                }
                EXPECT_LE(std::fabs(value - ref_value), DBL_EPSILON)
                    << "Field " << elt.first
                    << " was not read correctly from "
                       "the data file ";
            }
        }
    }
}
} /* namespace tests */
