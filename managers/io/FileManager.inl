// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * IOManager.inl
 *
 *  Created on: 17 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef MANAGERS_IO_FILEMANAGER_INL_
#define MANAGERS_IO_FILEMANAGER_INL_

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <locale>
#include <sstream>

namespace gpr {
namespace io {

inline double parseLocaleFreeDouble(const char *text)
{
    if (text == nullptr) return 0.0;
    while (*text != '\0' && std::isspace(static_cast<unsigned char>(*text))) {
        ++text;
    }
    if (text[0] == '\0') return 0.0;
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L && \
    !defined(__APPLE__)
    const char *const end = text + std::strlen(text);
    double value = 0.0;
    const auto parsed = std::from_chars(text, end, value);
    if (parsed.ec == std::errc::result_out_of_range) {
        for (const char *p = text; *p != '\0'; ++p) {
            if (*p == '-') return -HUGE_VAL;
            if ((*p >= '0' && *p <= '9') || *p == '.') return HUGE_VAL;
        }
        return HUGE_VAL;
    }
    if (parsed.ptr == text) return 0.0;
    return value;
#else
    std::istringstream in(text);
    in.imbue(std::locale::classic());
    double value = 0.0;
    in >> value;
    if (in.fail()) return 0.0;
    return value;
#endif
}

inline std::vector<std::string> FileManager::splitString(const std::string &str,
                                                         std::string _regex)
{
    std::regex re(_regex);
    std::sregex_token_iterator re_it(str.begin(), str.end(), re, -1);
    return std::vector<std::string>(re_it, std::sregex_token_iterator());
}

template <typename T>
void FileManager::convertStringToValue(
    std::map<std::string, std::vector<std::string> > &input_data,
    gpr::KeyValuePair<T> &parameters)
{
    if (input_data.find(parameters.key) != input_data.end()) {
        if (typeid(parameters.value) == typeid(int))
            parameters.value = std::atoi(input_data[parameters.key][0].c_str());
        if (typeid(parameters.value) == typeid(double))
            parameters.value =
                parseLocaleFreeDouble(input_data[parameters.key][0].c_str());
        if (typeid(parameters.value) == typeid(bool)) {
            const std::string &value = input_data[parameters.key][0];
            parameters.value = value == "true" || value == "1";
        }
    }
}

template <typename T>
void FileManager::convertStringToString(
    std::map<std::string, std::vector<std::string> > &input_data,
    gpr::KeyValuePair<T> &parameters)
{
    if (input_data.find(parameters.key) != input_data.end()) {
        parameters.value = input_data[parameters.key][0];
    }
}

template <typename T>
void FileManager::convertStringToValueArray(
    std::map<std::string, std::vector<std::string> > &input_data,
    gpr::KeyValuePair<T> &parameters)
{
    if (input_data.find(parameters.key) != input_data.end()) {
        // The destination is a fixed-extent array (cell_dimensions is
        // double[9], dist_sp double[4], param_trans double[2]); the source is
        // however many comma-separated fields the input file happens to carry.
        // Copy the overlap and report the surplus rather than writing past the
        // member into its neighbours.
        const size_t capacity = std::extent<T>::value;
        const std::vector<std::string> &values = input_data[parameters.key];
        const size_t count = std::min(capacity, values.size());
        for (size_t n = 0; n < count; ++n) {
            if (typeid(parameters.value[0]) == typeid(int))
                parameters.value[n] = std::atoi(values[n].c_str());
            if (typeid(parameters.value[0]) == typeid(double))
                parameters.value[n] = parseLocaleFreeDouble(values[n].c_str());
        }
        if (values.size() > capacity) {
            gpr::io::ErrorManager err_man;
            err_man << "Key '" << parameters.key << "' supplies "
                    << values.size() << " values for an array of " << capacity
                    << "; extra values ignored.\n";
        }
    }
}

template <typename T>
void FileManager::convertStringToStringArray(
    std::map<std::string, std::vector<std::string> > &input_data,
    gpr::KeyValuePair<T> &parameters)
{
    if (input_data.find(parameters.key) != input_data.end()) {
        for (size_t n = 0; n < input_data[parameters.key].size(); ++n) {
            parameters.value[n] = input_data[parameters.key][n];
        }
    }
}

template <typename T>
void FileManager::readDataFile(const std::string file_name,
                               std::map<std::string, T *> &data)
{
    std::ifstream is;
    std::string line;
    char split_char = ' ';

    is.open(file_name.c_str(), std::ios::in);

    if (!is.is_open()) {
        gpr::io::ErrorManager err_man;
        err_man << "Input file '" << file_name << "' cannot be opened.\n";
        return;
    }

    // Read the file by data sets:
    //  first - field name and dimensions
    //  second - values
    while (std::getline(is, line)) {
        if (!line.empty()) {
            std::vector<std::string> split_line;
            std::string key = "";

            split_line = splitString(line, std::string(1, split_char));

            // A header is "<name> <rows> <cols>". Anything shorter is not one:
            // skip it rather than indexing the split out of range.
            if (split_line.size() < 3) continue;

            key = split_line[0];

            if (data.find(key) != data.end()) {
                T *field = data[key];
                // Dimensions are attacker-controlled text. Reject anything
                // negative or unparseable before it reaches resize(), where
                // Index_t's unsignedness would turn -1 into 4294967295.
                const long rows_in = std::atol(split_line[1].c_str());
                const long cols_in = std::atol(split_line[2].c_str());
                if (rows_in < 0 || cols_in < 0 ||
                    static_cast<unsigned long>(rows_in) >
                        std::numeric_limits<gpr::Index_t>::max() ||
                    static_cast<unsigned long>(cols_in) >
                        std::numeric_limits<gpr::Index_t>::max()) {
                    gpr::io::ErrorManager err_man;
                    err_man << "Field '" << key << "' declares dimensions ("
                            << rows_in << " x " << cols_in
                            << ") that do not fit this build; skipped.\n";
                    continue;
                }
                const gpr::Index_t num_elts_i =
                    static_cast<gpr::Index_t>(rows_in);
                const gpr::Index_t num_elts_j =
                    static_cast<gpr::Index_t>(cols_in);

                field->resize(num_elts_i, num_elts_j);

                // Get values
                if (!std::getline(is, line) || line.empty()) {
                    gpr::io::ErrorManager err_man;
                    err_man << "Field '" << key
                            << "' has no value line; left zero-filled.\n";
                    continue;
                }

                split_line.clear();
                split_line = splitString(line, std::string(1, split_char));

                // Stop at the declared extent: a value line longer than
                // rows*cols must not run off the end of the field, and a
                // zero column count would leave counter_j pinned below.
                const size_t capacity = static_cast<size_t>(num_elts_i) *
                                        static_cast<size_t>(num_elts_j);
                const size_t count = std::min(capacity, split_line.size());
                gpr::Index_t counter_i = 0;
                gpr::Index_t counter_j = 0;
                for (size_t n = 0; n < count; ++n) {
                    field->operator()(counter_i, counter_j) =
                        parseLocaleFreeDouble(split_line[n].c_str());
                    ++counter_j;
                    if (counter_j == num_elts_j) {
                        ++counter_i;
                        counter_j = 0;
                    }
                }
                if (split_line.size() > capacity) {
                    gpr::io::ErrorManager err_man;
                    err_man << "Field '" << key << "' declares " << num_elts_i
                            << " x " << num_elts_j << " but supplies "
                            << split_line.size()
                            << " values; extra values ignored.\n";
                }
            }
        }
    }

    is.close();

    // Print if needed
    //    for(std::pair<std::string, gpr::Field<T>*> elt : data) {
    //        std::cout << elt.first << "\n";
    //        for(Index_t n = 0; n < elt.second->getDimensions(); ++n)
    //            for(Index_t m = 0; m < elt.second->getSize(n); ++m)
    //                std::cout << elt.second->operator()(n, m) << " ";
    //        std::cout << "\n";
    //    }
}

template <typename T>
bool FileManager::readFromPlainFile(const std::string file_name, T &field)
{
    std::ifstream in_stream;
    in_stream.open(file_name, std::ios::in);

    if (!in_stream.is_open()) {
        io::ErrorManager err;
        err << "Error! Reference data file '" << file_name << "' not found!\n";
        return false;
    }
    in_stream.imbue(std::locale::classic());

    // A short or malformed file leaves the tail of `field` holding whatever it
    // held before, which reads downstream as data. Report the truncation.
    decltype(field.size()) n = 0;
    for (; n < field.size(); ++n) {
        if (!(in_stream >> *(field.data() + n))) break;
    }
    in_stream.close();
    if (n != field.size()) {
        io::ErrorManager err;
        err << "Error! File '" << file_name << "' supplied " << n << " of "
            << field.size() << " expected values.\n";
        return false;
    }
    return true;
}

template <typename T>
bool FileManager::writePlainFile(const std::string file_name, const T &field,
                                 std::ios::openmode mode)
{
    std::ofstream out_stream;

    out_stream.open(file_name, mode);

    if (!out_stream.is_open()) {
        io::ErrorManager err;
        err << "Error! Can't create file '" << file_name << "'!\n";
        return false;
    }
    out_stream.imbue(std::locale::classic());

    for (Eigen::Index n = 0; n < field.size(); ++n) {
        out_stream << *(field.data() + n) << "\n";
    }
    out_stream.close();
    return true;
}

} /* namespace io */
} /* namespace gpr */

#endif /* MANAGERS_IO_FILEMANAGER_INL_ */
