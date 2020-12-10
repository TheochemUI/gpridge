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
    std::vector<std::vector<double> > orient_init_ref(10,
                                                      std::vector<double>(6));
    std::vector<std::vector<double> > orient_start_ref(10,
                                                       std::vector<double>(6));

    dict["orient_init"] = &orient_init;
    dict["orient_start"] = &orient_start;

    fm.readDataFile("input/orients_CuH2.dat", dict);

    // Reference values
    orient_init_ref = {
        {-381.039179998923e-003, -511.455509974995e-003, 441.129029376559e-003, -359.573063939991e-003, -73.4979445112717e-003, -513.743951696452e-003},
        {-77.1689037038080e-003, -839.415405967486e-003, -282.301872835315e-003, -370.469828478020e-003, -263.470187160892e-003, -55.3891305595017e-003},
        {-123.264150879144e-003, 736.671824016881e-003, -216.627081878933e-003, -94.7294504674924e-003, -594.564802927855e-003, -180.865437654047e-003},
        {-554.047014718916e-003, 12.5466192807221e-003, 353.257417146617e-003, 167.398605153013e-003, -290.122056063233e-003, -675.196700699174e-003},
        {483.600882672081e-003, 679.036658882896e-003, 39.9134726796635e-003, -327.885593384626e-003, 396.738432304994e-003, -196.305809525786e-003},
        {-176.419817162405e-003, 332.846782207165e-003, -520.168909287922e-003, -734.787771082550e-003, 157.972461347585e-003, 150.482578460955e-003},
        {51.9965609316724e-003, 271.445180699078e-003, 591.460088400957e-003, 530.363707224564e-003, -310.731467252035e-003, 442.661415388409e-003},
        {115.361352765353e-003, -336.628913718409e-003, -794.594277789360e-003, 430.802741305286e-003, -235.468977059636e-003, 30.9196598890857e-003},
        {-349.531129777768e-003, -683.466527861707e-003, 75.6352374463110e-003, -27.3909160896034e-003, 528.531292955935e-003, 353.391023580791e-003},
        {301.751801624387e-003, -214.538998261048e-003, -268.239797876447e-003, -363.569311015381e-003, 142.662011684895e-003, 799.018889505502e-003}};
    orient_start_ref =
        {{94.9108507060293e-003, -488.645131128750e-003, 534.206068699137e-003, 427.908754568710e-003, 445.087808968216e-003, -292.630624642682e-003},
        {326.690545851409e-003, 205.846575501501e-003, 781.620528935260e-003, 331.326134375684e-003, 360.444689295542e-003, 16.5058168802540e-003},
        {-708.349996740828e-003, -204.096108507056e-003, -416.631273824108e-003, -310.068084895843e-003, 305.213186320404e-003, -306.114579702465e-003},
        {512.986661065573e-003, -1.69796867104029e-003, 517.071353327772e-003, -673.246721707495e-003, 100.244903166054e-003, 78.5418941604593e-003},
        {34.4984019041303e-003, 585.607973336370e-003, -94.2583117381946e-003, -59.4628750603239e-003, -517.942346031533e-003, -612.526264886746e-003},
        {140.753569576148e-003, -113.093512448218e-003, 228.347421793296e-003, -404.643841841491e-003, 865.129553658217e-003, 55.4072350956599e-003},
        {584.016240139792e-003, -126.571987548755e-003, -90.6406471684911e-003, 384.898481862209e-003, 309.991086562073e-003, -624.858000840230e-003},
        {-375.815049654056e-003, -501.036350005880e-003, -104.940939208320e-003, 155.267825842232e-003, 756.705478995979e-003, -1.32061352112205e-003},
        {-643.878476201052e-003, 368.817256888849e-003, 207.887598732420e-003, -42.4008461495585e-003, 483.125430890038e-003, -413.484064351191e-003},
        {361.074008609897e-003, 303.383100858247e-003, 304.091157791864e-003, -634.945859950378e-003, 284.575441045941e-003, -448.300563749592e-003}};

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
