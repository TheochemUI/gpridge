/*
 * FileManagerTest.cpp
 *
 *  Created on: 17 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "FileManagerTest.h"

#include <cmath>
#include <filesystem>
#include <fstream>

namespace gpr {
namespace tests {

FileManagerTest::FileManagerTest() { }

FileManagerTest::~FileManagerTest() { }

TEST_F(FileManagerTest, ReadInputFile)
{
    gpr::InputParameters parameters;

    io_manager.readInputFile("input/input.dat", parameters);

    EXPECT_EQ(parameters.i_dist.value, 0)
        << "Parameter 'i_dist' from the input file was not read correctly.";

    EXPECT_LE(std::fabs(parameters.dist_sp.value[0] - 0.02), DBL_EPSILON)
        << "Parameter 'dist_sp[0]' from the input file was not read correctly.";
    EXPECT_LE(std::fabs(parameters.dist_sp.value[1] - 0.3), DBL_EPSILON)
        << "Parameter 'dist_sp[1]' from the input file was not read correctly.";
    EXPECT_LE(std::fabs(parameters.dist_sp.value[2] - 1.), DBL_EPSILON)
        << "Parameter 'dist_sp[2]' from the input file was not read correctly.";
    EXPECT_LE(std::fabs(parameters.dist_sp.value[3] - 3.), DBL_EPSILON)
        << "Parameter 'dist_sp[3]' from the input file was not read correctly.";

    EXPECT_EQ(parameters.method_rot.value, "LBFGS_alg")
        << "Parameter 'method_rot' from the input file was not read correctly.";

    EXPECT_LE(std::fabs(parameters.ratio_at_limit.value - 0.666666666666667),
              DBL_EPSILON)
        << "Parameter 'ratio_at_limit' from the input file was not read "
           "correctly.";

    EXPECT_EQ(parameters.num_bigiter.value, 300)
        << "Parameter 'num_bigiter' from the input file was not read "
           "correctly.";

    EXPECT_EQ(parameters.start_prune_at.value, 8)
        << "Parameter 'start_prune_at' from the input file was not read "
           "correctly.";

    EXPECT_EQ(parameters.nprune_vals.value, 3)
        << "Parameter 'nprune_vals' from the input file was not read "
           "correctly.";

    EXPECT_EQ(parameters.prune_threshold.value, 0.3)
        << "Parameter 'prune_threshold' from the input file was not read "
           "correctly.";

    EXPECT_EQ(parameters.curvature_mode.value, "exact")
        << "Parameter 'curvature_mode' default was not set correctly.";
}

TEST_F(FileManagerTest, ReadDataFile)
{
    gpr::FieldMatrixd orient_init, orient_start;
    std::map<std::string, gpr::FieldMatrixd*> dict;
    std::vector<double> orient_init_ref(60);
    std::vector<double> orient_start_ref(60);

    dict["orient_init"] = &orient_init;
    dict["orient_start"] = &orient_start;

    io_manager.readDataFile("input/orients_CuH2.dat", dict);

    // Reference values
    if (!io_manager.readFromPlainFile(
            "tests/reference/managers/io/ReferenceOrientInit.dat",
            orient_init_ref)) {
        return;
    }

    if (!io_manager.readFromPlainFile(
            "tests/reference/managers/io/ReferenceStartInit.dat",
            orient_start_ref)) {
        return;
    }

    for (std::pair<std::string, gpr::FieldMatrixd*> elt: dict) {
        gpr::Index_t counter = 0;
        for (gpr::Index_t n = 0; n < elt.second->rows(); ++n) {
            for (gpr::Index_t m = 0; m < elt.second->cols(); ++m) {
                double value = elt.second->operator()(n, m);
                double ref_value = 0.;

                if (elt.first == "orient_init") {
                    ref_value = orient_init_ref[counter];
                }
                if (elt.first == "orient_start") {
                    ref_value = orient_start_ref[counter];
                }
                ++counter;

                EXPECT_LE(std::fabs(value - ref_value), DBL_EPSILON)
                    << "Field " << elt.first
                    << " was not read correctly from "
                       "the data file ";
            }
        }
    }
}

TEST_F(FileManagerTest, IntegerValuesRejectNonNumericAndOverflow)
{
    const auto path = std::filesystem::temp_directory_path() /
                      "gpridge-report-level-parse.dat";
    auto write = [&](const char* text) {
        std::ofstream out(path);
        EXPECT_TRUE(static_cast<bool>(out)) << path;
        out << "report_level = " << text << "\n";
    };
    auto read_level = [&](const char* text) {
        write(text);
        gpr::InputParameters parameters;
        io_manager.readInputFile(path.string(), parameters);
        return parameters.report_level.value;
    };
    EXPECT_EQ(read_level("255"), 255);
    EXPECT_EQ(read_level("+7"), 7);
    for (const char* text: {"4294967296", "-4294967296", "abc", "12abc"}) {
        gpr::InputParameters parameters;
        write(text);
        EXPECT_THROW(io_manager.readInputFile(path.string(), parameters),
                     std::invalid_argument)
            << text;
        EXPECT_EQ(parameters.report_level.value, 1) << text;
    }
    std::filesystem::remove(path);
}

} /* namespace tests */
} /* namespace gpr */
