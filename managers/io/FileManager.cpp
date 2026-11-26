// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * FileManager.cpp
 *
 *  Created on: 17 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "FileManager.h"

#include <cstdlib>

#include "../../data_types/EigenHelpers.h"
#ifdef USE_READCON
#include "readcon-core.h"
#endif

namespace gpr {
namespace io {

FileManager::FileManager() { }

FileManager::~FileManager() { }

void FileManager::readInputFile(const std::string file_name,
                                gpr::InputParameters& parameters)
{
    std::ifstream is;
    std::string line;
    std::map<std::string, std::vector<std::string> > input_data;

    char comment_char = '%';     // Change these two characters to modify the
    char assignment_char = '=';  // comment symbol and the assignment operator

    char open_array_char = '[';       // Change these characters to modify the
    char close_array_char = ']';      // opening and closing brackets for arrays
    char array_separator_char = ',';  // and the separator character

    std::string empy_value =
        "none";  // Used to keep some strings empty in the file

    is.open(file_name.c_str(), std::ios::in);

    if (!is.is_open()) {
        io::ErrorManager err;
        err << "Input file '" << file_name << "' cannot be opened.\n";
        return;
    }

    // Read the file line-by-line
    while (std::getline(is, line)) {
        // Process the line only if it is not empty
        if (!line.empty()) {
            std::vector<std::string> split_line;
            size_t comment_pos = 0;
            bool array_as_value = false;

            // Remove all tabs and white spaces if there are any
            line.erase(std::remove(line.begin(), line.end(), '\t'), line.end());
            line.erase(std::remove(line.begin(), line.end(), ' '), line.end());

            // A line that was only whitespace is now empty; skip it before the
            // line[0] access below (otherwise an out-of-range read aborts).
            if (line.empty()) continue;

            // Skip the following steps if the line is a comment
            if (line[0] == comment_char) continue;

            // Check and remove any characters after (and including) the comment
            // indicator
            comment_pos = line.find_first_of(comment_char);
            if (comment_pos != std::string::npos)
                line.erase(line.begin() + comment_pos, line.end());

            // Split the line using the assignment character
            split_line = splitString(line, std::string(1, assignment_char));

            // A well-formed entry is exactly "key = value" (two fields). A line
            // with no assignment char -- a stray token, or binary bytes from a
            // file handed to the text reader by mistake -- splits into fewer
            // than two fields; skip it instead of indexing split_line[1] out of
            // range. The size()==2 check below handles the too-many-fields
            // case.
            if (split_line.size() < 2) continue;

            // "key=" leaves an empty value. size() - 1 below would wrap to
            // SIZE_MAX, so drop the line before indexing into it.
            if (split_line[1].empty()) continue;

            // Check if the value is a valid array. It should have both opening
            // and closing brackets
            if (split_line[1][0] == open_array_char ||
                split_line[1][split_line[1].size() - 1] == close_array_char) {
                if (split_line[1][0] != open_array_char ||
                    split_line[1][split_line[1].size() - 1] !=
                        close_array_char) {
                    io::ErrorManager err;
                    err << "Malformed array value for key '" << split_line[0]
                        << "' (unbalanced brackets); line skipped.\n";
                    continue;
                } else {
                    split_line[1].erase(
                        std::remove(split_line[1].begin(), split_line[1].end(),
                                    open_array_char),
                        split_line[1].end());
                    split_line[1].erase(
                        std::remove(split_line[1].begin(), split_line[1].end(),
                                    close_array_char),
                        split_line[1].end());
                    array_as_value = true;
                }
            }

            // A well-formed entry is exactly "key = value". More fields means
            // a second assignment character on the line, and silently keeping
            // split_line[1] would drop the rest.
            if (split_line.size() != 2) {
                io::ErrorManager err;
                err << "Key '" << split_line[0] << "' has " << split_line.size()
                    << " assignment-separated fields, expected 2; line "
                       "skipped.\n";
                continue;
            }

            // Add the result to the map
            if (!array_as_value) {
                input_data[split_line[0]].resize(1);
                if (split_line[1] == empy_value) split_line[1] = "";
                input_data[split_line[0]][0] = split_line[1];
            } else {
                std::vector<std::string> split_array;
                split_array = splitString(split_line[1],
                                          std::string(1, array_separator_char));

                input_data[split_line[0]].resize(split_array.size());

                for (size_t n = 0; n < split_array.size(); ++n) {
                    if (split_array[n] == empy_value) split_array[n] = "";
                    input_data[split_line[0]][n] = split_array[n];
                }
            }
        }
    }

    // Print the data if needed
    //    for(std::map<std::string, std::vector<std::string> >::iterator
    //            it_beg = input_data.begin(),
    //            it_end = input_data.end();
    //            it_beg != it_end; ++it_beg) {
    //        std::cout << it_beg->first << " : [";
    //        for(size_t n = 0, end = it_beg->second.size(); n < end; ++n) {
    //            std::cout << it_beg->second[n];
    //            if (n < end - 1)
    //                std::cout << " ";
    //        }
    //        std::cout << "]\n";
    //    }

    convertStringToValue(input_data, parameters.i_dist);
    convertStringToValue(input_data, parameters.i_run);
    convertStringToValue(input_data, parameters.actdist_fro);
    convertStringToValue(input_data, parameters.eval_image1);
    convertStringToValue(input_data, parameters.initrot_nogp);
    convertStringToValue(input_data, parameters.num_iter_initrot);
    convertStringToValue(input_data, parameters.num_iter_rot_gp);
    convertStringToValue(input_data, parameters.divisor_T_dimer_gp);
    convertStringToValue(input_data, parameters.T_dimer);
    convertStringToValue(input_data, parameters.T_anglerot_init);
    convertStringToValue(input_data, parameters.T_anglerot_gp);
    convertStringToValue(input_data, parameters.disp_max);
    convertStringToValue(input_data, parameters.ratio_at_limit);
    convertStringToValue(input_data, parameters.num_bigiter);
    convertStringToValue(input_data, parameters.num_iter);
    convertStringToValue(input_data, parameters.islarge_num_iter);
    convertStringToValue(input_data, parameters.dimer_sep);
    convertStringToValue(input_data, parameters.gp_sigma2);
    convertStringToValue(input_data, parameters.jitter_sigma2);
    convertStringToValue(input_data, parameters.sigma2);
    convertStringToValue(input_data, parameters.magnSigma2);
    convertStringToValue(input_data, parameters.constSigma2);
    convertStringToValue(input_data, parameters.prior_mu);
    convertStringToValue(input_data, parameters.prior_nu);
    convertStringToValue(input_data, parameters.prior_s2);
    convertStringToValue(input_data, parameters.report_level);
    convertStringToValue(input_data, parameters.max_iter);
    convertStringToValue(input_data, parameters.tolerance_func);
    convertStringToValue(input_data, parameters.tolerance_sol);
    convertStringToValue(input_data, parameters.lambda_limit);
    convertStringToValue(input_data, parameters.lambda);
    convertStringToString(input_data, parameters.curvature_mode);

    convertStringToValue(input_data, parameters.use_prune);
    convertStringToValue(input_data, parameters.start_prune_at);
    convertStringToValue(input_data, parameters.nprune_vals);
    convertStringToValue(input_data, parameters.prune_threshold);
    convertStringToValue(input_data, parameters.es_threshold);
    convertStringToValue(input_data, parameters.es_use_adaptive_threshold);
    convertStringToValue(input_data, parameters.es_adaptive_A);
    convertStringToValue(input_data, parameters.es_adaptive_floor);
    convertStringToValue(input_data, parameters.es_t_min);
    convertStringToValue(input_data, parameters.es_delta_explore);
    convertStringToValue(input_data, parameters.es_half_life);

    convertStringToString(input_data, parameters.method_rot);
    convertStringToString(input_data, parameters.method_trans);
    convertStringToString(input_data, parameters.load_file);
    convertStringToString(input_data, parameters.save_file);

    convertStringToString(input_data, parameters.debug_output_dir);
    convertStringToString(input_data, parameters.debug_output_file_R);
    convertStringToString(input_data, parameters.debug_output_file_E);
    convertStringToString(input_data, parameters.debug_output_file_G);
    convertStringToString(input_data, parameters.debug_output_file_extension);
    convertStringToValue(input_data, parameters.debug_offset_from_mid_point);
    convertStringToValue(input_data, parameters.debug_dy);
    convertStringToValue(input_data, parameters.debug_dz);
    convertStringToValue(input_data, parameters.debug_level);

    convertStringToString(input_data, parameters.optimization_alg);
    convertStringToString(input_data, parameters.check_derivative);

    convertStringToValueArray(input_data, parameters.dist_sp);
    convertStringToValueArray(input_data, parameters.param_trans);
    convertStringToValueArray(input_data, parameters.cell_dimensions);

    is.close();
}

bool FileManager::writeXYZFile(const std::string file_name,
                               const gpr::Coord& field, std::ios::openmode mode)
{
#ifdef USE_READCON
    const gpr::Index_t n = gpr::coord::numPoints(field);
    const double cell[3] = {25.0, 25.0, 25.0};
    const double angles[3] = {90.0, 90.0, 90.0};
    readcon::RKRConFrameBuilder* builder = readcon::rkr_frame_new(
        cell, angles, "Generated by gpridge", nullptr, "", "");
    if (!builder) return EXIT_FAILURE;
    for (gpr::Index_t i = 0; i < n; ++i) {
        const Eigen::Vector3d v = gpr::coord::at(field, 0, i);
        if (readcon::rkr_frame_add_atom(builder, "X", v(0), v(1), v(2), false,
                                        static_cast<std::uint64_t>(i),
                                        1.0) != 0) {
            readcon::free_rkr_frame_builder(builder);
            return EXIT_FAILURE;
        }
    }
    readcon::RKRConFrame* frame = readcon::rkr_frame_builder_build(builder);
    if (!frame) return EXIT_FAILURE;
    const bool append = (mode & std::ios::app) != 0;
    readcon::RKRConFrameWriter* writer =
        append ? readcon::create_writer_from_path_append_c(file_name.c_str())
               : readcon::create_writer_from_path_c(file_name.c_str());
    if (!writer) {
        readcon::free_rkr_frame(frame);
        return EXIT_FAILURE;
    }
    const readcon::RKRConFrame* frames[] = {frame};
    const int status = readcon::rkr_writer_extend(writer, frames, 1);
    readcon::free_rkr_writer(writer);
    readcon::free_rkr_frame(frame);
    return status == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
#else
    std::ofstream out_stream;

    out_stream.open(file_name, mode);

    if (out_stream.is_open()) {
        for (gpr::Index_t n = 0; n < gpr::coord::numPoints(field); ++n) {
            Eigen::Vector3d v = gpr::coord::at(field, 0, n);
            out_stream << v(0) << " " << v(1) << " " << v(2) << "\n";
        }
        out_stream.close();
        return EXIT_SUCCESS;
    } else {
        io::ErrorManager err;
        err << "Error! Can't create file '" << file_name << "'!";
        return EXIT_FAILURE;
    }
#endif
}

} /* namespace io */
} /* namespace gpr */
